"""
Run SQL on a DuckDB database with the Flock extension, for the pipeline's
execution steps (align_correct). Same setup as examples/db15k/flock_sql/run_query.py:

- Runs on a Flock copy (<db>_flock.duckdb next to <db>.duckdb, or the name in
  FLOCK_DB), created on first use, because Flock stores model definitions in
  the database file. The raw database stays untouched.
- Calls go to the provider of FLOCK_MODEL (OpenAI, or Mistral's OpenAI-compatible
  API; see llm/providers.py). The key goes only into a temporary session secret.
- The model name 'vision' points to FLOCK_MODEL (default gpt-6.1-sol);
  requests run concurrently (is_async).
- Images are read from the benchmark's source_knowledge_graphs/<graph>/images/.
  The raw database stores them as data/<graph>/images/...; the Flock copy has
  images.path rewritten once to source_knowledge_graphs/<graph>/images/...
  (see fix_image_paths), so queries must run with the benchmark repository root
  (MMKG-QA-Bench) as the working directory.
- Large image filters run in chunks (see run_chunked): when the llm_filter step
  would check more than CHUNK_MIN images, its input is split into groups of
  CHUNK_SIZE. A dropped request then only retries its own chunk instead of
  restarting every image. The SQL's result is the same.
"""

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import duckdb

from llm import providers

_lock = threading.Lock()
CHUNK_MIN = int(os.environ.get("FLOCK_CHUNK_MIN", 200))    # chunk when more images than this
CHUNK_SIZE = int(os.environ.get("FLOCK_CHUNK_SIZE", 50))   # images per chunk
RETRIES = 6


def _flock_db_path(db_path):
    db_path = Path(db_path)
    if os.environ.get("FLOCK_DB"):
        return Path(os.environ["FLOCK_DB"])
    stem = db_path.stem.replace("_raw", "")
    return db_path.with_name(f"{stem}_flock.duckdb")


# Image paths: data/<graph>/images/... in the raw database -> the benchmark's image folders
OLD_IMAGE_PREFIX = "data/"
NEW_IMAGE_PREFIX = "source_knowledge_graphs/"
_paths_fixed = set()  # Flock copies already checked in this process


def fix_image_paths(con):
    """Point images.path at source_knowledge_graphs/<graph>/images/ (a no-op once done)."""
    con.execute(f"UPDATE images SET path = '{NEW_IMAGE_PREFIX}' || substr(path, {len(OLD_IMAGE_PREFIX) + 1}) "
                f"WHERE starts_with(path, '{OLD_IMAGE_PREFIX}')")


def connect(db_path):
    """Open a Flock-ready connection (one per call; DuckDB connections aren't shared across threads)."""
    flock_db = _flock_db_path(db_path)
    with _lock:
        if not flock_db.exists():
            shutil.copy(db_path, flock_db)
        con = duckdb.connect(str(flock_db))
        if flock_db not in _paths_fixed:
            fix_image_paths(con)
            _paths_fixed.add(flock_db)
        try:
            con.execute("LOAD flock")
        except duckdb.Error:
            con.execute("INSTALL flock FROM community")
            con.execute("LOAD flock")
        # Both providers are OpenAI-compatible, so Flock uses an OPENAI secret for either
        key, base, _ = providers.provider(os.environ.get("FLOCK_MODEL", "gpt-6.1-sol"))
        key = key.replace("'", "''")
        base = f", BASE_URL '{base.replace(chr(39), chr(39) * 2)}'" if base else ""
        con.execute(f"CREATE OR REPLACE SECRET (TYPE OPENAI, API_KEY '{key}'{base})")
        _set_batch(con, 1)
    return con


# llm_filter sends one image per request (max_batch_size 1). llm_first must compare several
# images in one request: with max_batch_size 1 it fails ("returned ID '1' which is not a valid
# flock_row_id"), every time once a few images reach it. So its step runs with a larger batch.
FIRST_BATCH = int(os.environ.get("FLOCK_FIRST_BATCH", 10))

TIMEOUT = None  # seconds; set by check_and_correct.get_sql_ans_err for each SQL run


def _set_batch(con, size):
    model = providers.provider(os.environ.get("FLOCK_MODEL", "gpt-6.1-sol"))[2]  # API model name
    args = json.dumps({"tuple_format": "json", "max_batch_size": size, "is_async": True})
    verb = "UPDATE" if con.execute("GET MODEL 'vision'").fetchall() else "CREATE"
    con.execute(f"{verb} MODEL('vision', '{model}', 'openai', {args})")


def split_ctes(sql):
    """Split 'WITH a AS (...), b AS MATERIALIZED (...) SELECT ...' into
    ([(name, header, body), ...], main_select). Returns None if it can't."""
    m = re.match(r"\s*WITH\s+", sql, flags=re.I)
    if not m:
        return None
    i, ctes = m.end(), []
    while True:
        h = re.compile(r"(\w+)(\s+AS\s+(?:NOT\s+)?(?:MATERIALIZED\s+)?)\(", re.I).match(sql, i)
        if not h:
            return None
        depth, j, quote = 1, h.end(), None
        while j < len(sql) and depth:  # find the matching ")", skipping quoted text
            ch = sql[j]
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if depth:
            return None
        ctes.append((h.group(1), h.group(2), sql[h.end():j - 1]))
        rest = re.compile(r"\s*,\s*").match(sql, j)
        if rest:
            i = rest.end()
        else:
            return ctes, sql[j:].strip().rstrip(";")


def _join(ctes, main):
    return "WITH " + ", ".join(f"{n}{h}({b})" for n, h, b in ctes) + " " + main


def _retry(con, sql, what):
    for attempt in range(1, RETRIES + 1):
        try:
            return con.execute(sql)
        except duckdb.Error as e:
            # provider errors, and the occasional bad llm_first reply ("returned ID 'N' which is
            # not a valid flock_row_id"), are transient: retry only this step, not the image filtering
            if not ("[ModelProvider]" in str(e) or "Invalid LLM response" in str(e)) or attempt == RETRIES:
                raise
            print(f"Flock error in {what} ({e}); retrying ({attempt}/{RETRIES})")
            time.sleep(5 * attempt)


def run_chunked(con, sql):
    """Run the SQL with its llm_filter step done in chunks. Returns a DataFrame,
    or None when the SQL doesn't have the expected shape or is small enough."""
    parts = split_ctes(sql)
    if not parts:
        return None
    ctes, main = parts
    # the image-filter step: first CTE calling llm_filter, reading one earlier CTE
    k = next((k for k, (_, _, b) in enumerate(ctes) if "llm_filter(" in b.lower()), None)
    if k is None:
        return None
    code = re.sub(r"'(?:[^']|'')*'", "''", ctes[k][2])  # ignore words inside prompts ("from left to right")
    if re.search(r"\bJOIN\b", code, flags=re.I):
        return None
    src = re.search(r"\bFROM\s+(\w+)", code, flags=re.I)
    names = [n for n, _, _ in ctes[:k]]
    if not src or src.group(1) not in names:
        return None
    src = src.group(1)
    try:  # setup only (no LLM calls yet): if this fails, the caller runs the SQL as is
        con.execute("CREATE OR REPLACE TEMP TABLE __flock_src AS SELECT row_number() OVER () AS __rn, * FROM ("
                    + _join(ctes[:k], f"SELECT * FROM {src}") + ")")
    except duckdb.Error as e:
        print(f"Chunked run not possible ({e}); running the SQL as is")
        return None
    n = con.execute("SELECT count(*) FROM __flock_src").fetchall()[0][0]
    size = CHUNK_SIZE if n > CHUNK_MIN else max(n, 1)  # small inputs: one chunk (same as running as is)
    chunks = range(0, max(n, 1), size)
    if len(chunks) > 1:
        print(f"Flock: {n} images for llm_filter, in {len(chunks)} chunks of {size}")
    start = time.time()
    for c, a in enumerate(chunks, 1):
        # the caller's timeout (func_timeout) can't interrupt DuckDB while Flock is sending
        # requests, so the limit is also checked here, between chunks
        if TIMEOUT and time.time() - start > TIMEOUT:
            raise TimeoutError(f"SQL execution timed out after {TIMEOUT}s (stopped at chunk {c}/{len(chunks)})")
        part = [(nm, h, f"SELECT * EXCLUDE (__rn) FROM __flock_src WHERE __rn > {a} AND __rn <= {a + size}")
                if nm == src else (nm, h, b) for nm, h, b in ctes[:k]]
        q = f"SELECT * FROM ({_join(part, ctes[k][2])})"
        _retry(con, "CREATE OR REPLACE TEMP TABLE __flock_chunk AS " + q, f"chunk {c}/{len(chunks)}")
        if c == 1:
            con.execute("CREATE OR REPLACE TEMP TABLE __flock_scored AS " + _normalized(con, "__flock_chunk"))
            target = {r[0]: r[1] for r in con.execute("DESCRIBE __flock_scored").fetchall()}
        else:
            con.execute("INSERT INTO __flock_scored " + _normalized(con, "__flock_chunk", target))
    # the rest of the SQL (llm_first etc.) reads the already-filtered results
    final = ctes[:k] + [(ctes[k][0], ctes[k][1], "SELECT * FROM __flock_scored")] + ctes[k + 1:]
    # the llm_first step: run it once into a table, so we can read which image it picked
    p = next((p for p in range(k + 1, len(final)) if "llm_first(" in final[p][2].lower()), None)
    if p is not None:
        _set_batch(con, FIRST_BATCH)
        try:
            _retry(con, "CREATE OR REPLACE TEMP TABLE __flock_picked AS SELECT * FROM ("
                   + _join(final[:p], final[p][2]) + ")", "llm_first step")
        finally:
            _set_batch(con, 1)
        _record_picked(con)
        final[p] = (final[p][0], final[p][1], "SELECT * FROM __flock_picked")
    return _retry(con, _join(final, main), "final step").df()


_BOOLISH = r'\s*\[?\s*"?(true|false)"?\s*\]?\s*'  # true, false, [false], ["true"], ...


def _normalized(con, table, target=None):
    """SELECT over a chunk's results that turns yes/no answers the model wrapped
    oddly (e.g. the string '[false]') into booleans, and casts columns to the
    types of the first chunk (`target`) so the chunks can be stacked."""
    sel = []
    for name, typ, *_ in con.execute(f"DESCRIBE {table}").fetchall():
        col, want = f'"{name}"', (target or {}).get(name)
        if typ == "VARCHAR" and want in (None, "BOOLEAN"):
            bad, total = con.execute(
                f"SELECT count(*) FILTER (WHERE NOT regexp_full_match(lower({col}), '{_BOOLISH}')), "
                f"count({col}) FROM {table}").fetchall()[0]
            if total and not bad:
                want = "BOOLEAN"
        if want and want != typ:
            sel.append(f"TRY_CAST(trim(lower(CAST({col} AS VARCHAR)), '[] \"') AS {want}) AS {col}")
        else:
            sel.append(col)
    return "SELECT " + ", ".join(sel) + f" FROM {table}"


def _record_picked(con):
    """Save the image path(s) llm_first picked, read from its JSON result
    ([{"data": ["<path>"], "name": "path", "type": "image"}])."""
    from runner import tracking
    paths = []
    for row in con.execute("SELECT * FROM __flock_picked").fetchall():
        for v in row:
            try:
                for col in json.loads(v) if isinstance(v, str) else []:
                    if col.get("type") == "image" or col.get("name") == "path":
                        paths += col.get("data") or []
            except (ValueError, TypeError, AttributeError):
                pass
    tracking.set_picked(paths)


def query_df(sql, db_path, retries=RETRIES):
    """Run SQL and return a pandas DataFrame. Big image filters run in chunks;
    dropped provider requests are retried."""
    from runner import tracking
    con = connect(db_path)
    con.execute("SELECT flock_reset_metrics()")  # metrics then cover all attempts (failed ones cost too)
    try:
        # once the chunks have started (images already sent), errors are final:
        # never fall back to sending every image again in one go
        df = run_chunked(con, sql)
        if df is not None:
            return df
        for attempt in range(1, retries + 1):
            try:
                return con.execute(sql).df()
            except duckdb.Error as e:
                if "[ModelProvider]" not in str(e) or attempt == retries:
                    raise
                print(f"Flock provider error ({e}); retrying ({attempt}/{retries})")
                time.sleep(5 * attempt)
    finally:
        try:
            metrics = json.loads(con.execute("SELECT flock_get_metrics()").fetchall()[0][0])
            tracking.record_flock(metrics, os.environ.get("FLOCK_MODEL", "gpt-6.1-sol"), sql)
        finally:
            con.close()
