"""
Run a Flock SQL query file against a dataset's DuckDB database and print the result.
The dataset is this file's folder name (examples/<dataset>/...).

The query runs on a Flock-enabled copy of the database
(data/duckdb_<dataset>/<dataset>_flock.duckdb), created from <dataset>_raw.duckdb on first use.
A copy is used because Flock stores model definitions inside the database file,
and this keeps the raw database untouched.

Queries refer to the model as {'model_name': 'vision'}; --provider/--model choose
what that name points to. API keys are read from .env and only kept in a
temporary session secret, never written to the database:
  openai    -> OPENAI_API_KEY (default)
  mistral   -> MISTRAL_API_KEY, through Mistral's OpenAI-compatible API
  anthropic -> ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY_QA_INFERENCE)

Usage (from the repo root, so the relative image paths resolve):
  uv run --no-project -p 3.12 --with duckdb --with python-dotenv \
      examples/fb15k/flock_sql_single/run_query.py examples/fb15k/flock_sql_single/point_questions_00240.sql
  ... --provider anthropic --model claude-haiku-5-5
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import duckdb
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[3]
DATASET = Path(__file__).resolve().parents[1].name  # e.g. db15k

PROVIDERS = {
    # provider: (secret type, env vars to try, default model, extra model args)
    "openai": ("OPENAI", ["OPENAI_API_KEY"], "gpt-6-luna", {}),
    "mistral": ("OPENAI", ["MISTRAL_API_KEY"], "mistral-small-3.2", {}),
    "anthropic": ("ANTHROPIC", ["ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_QA_INFERENCE"],
                  "claude-haiku-5-5", {"model_parameters": {"max_tokens": 4096}}),
}
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_API_MODEL = {"mistral-small-3.2": "mistral-small-2506"}  # same as src/llm/providers.py


def main():
    p = argparse.ArgumentParser(description="Run a Flock SQL query against DuckDB.")
    p.add_argument("sql_file")
    p.add_argument("--db", default=str(REPO / f"data/duckdb_{DATASET}/{DATASET}_flock.duckdb"))
    p.add_argument("--source-db", default=str(REPO / f"data/duckdb_{DATASET}/{DATASET}_raw.duckdb"))
    p.add_argument("--provider", choices=PROVIDERS, default="openai")
    p.add_argument("--model", help="model behind Flock's 'vision' name (default per provider)")
    p.add_argument("--parallel", action="store_true", help="let Flock send requests concurrently (faster)")
    args = p.parse_args()

    secret_type, env_vars, default_model, extra_args = PROVIDERS[args.provider]
    model = args.model or default_model

    args.sql_file, args.db, args.source_db = (str(Path(f).resolve()) for f in (args.sql_file, args.db, args.source_db))
    os.chdir(REPO.parent.parent)  # image paths are relative to the benchmark repository root
    load_dotenv(REPO / ".env")
    load_dotenv(REPO.parent.parent / ".env")  # benchmark repository root
    key = next((os.environ[v] for v in env_vars if os.environ.get(v)), None)
    if not key:
        sys.exit(f"No API key found for {args.provider} (tried {', '.join(env_vars)} in .env)")

    db = Path(args.db)
    if not db.exists():
        print(f"Creating Flock copy: {db}")
        shutil.copy(args.source_db, db)

    con = duckdb.connect(str(db))
    try:
        con.execute("LOAD flock")
    except duckdb.Error:
        con.execute("INSTALL flock FROM community")
        con.execute("LOAD flock")
    # Images live in the benchmark's source_knowledge_graphs/<graph>/images/ (raw db: data/<graph>/images/)
    con.execute("UPDATE images SET path = 'source_knowledge_graphs/' || substr(path, 6) "
                "WHERE starts_with(path, 'data/')")

    # Temporary (in-memory) secret: the key is not persisted.
    key = key.replace("'", "''")
    base = ""
    if args.provider == "mistral":  # OpenAI-compatible API
        base = f", BASE_URL '{MISTRAL_BASE_URL}'"
        model = MISTRAL_API_MODEL.get(model, model)
    con.execute(f"CREATE OR REPLACE SECRET (TYPE {secret_type}, API_KEY '{key}'{base})")

    # One image per request; --parallel lets Flock send those requests concurrently.
    model_args = json.dumps({"tuple_format": "json", "max_batch_size": 1, "is_async": args.parallel, **extra_args})
    existing = con.execute("GET MODEL 'vision'").fetchall()
    verb = "UPDATE" if existing else "CREATE"
    provider = "openai" if args.provider == "mistral" else args.provider
    con.execute(f"{verb} MODEL('vision', '{model}', '{provider}', {model_args})")
    print(f"Model 'vision' -> {args.provider}/{model}")

    sql = Path(args.sql_file).read_text()
    start = time.time()
    # With many concurrent requests one can occasionally drop ("Empty streaming response"),
    # which aborts the whole query; retry a few times before giving up.
    for attempt in range(1, 4):
        try:
            print(con.sql(sql))
            break
        except duckdb.Error as e:
            if "[ModelProvider]" not in str(e) or attempt == 3:
                raise
            print(f"Provider error ({e}); retrying ({attempt}/3)...")
    print(f"{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
