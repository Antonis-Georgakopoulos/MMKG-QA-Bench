"""
Generate a description for every column of a DuckDB database with an LLM.

For each column the LLM receives:
  - the full database schema (tables/views, columns, types)
  - the target table and column names
  - sample rows from that table
  - up to 10 distinct values of the target column

Results are written to a JSON file: {table: {column: description}}.
The file is saved after every column, so an interrupted run can be resumed.

Usage:
  uv run -p 3.12 --with-requirements preprocessing/requirements.txt \
      preprocessing/column_descriptions_generation.py --dataset fb15k
"""

import argparse
import json
import os
import time
from pathlib import Path

import duckdb
from dotenv import load_dotenv
import sys

import dataset_paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm import providers  # noqa: E402

PROMPT_TEMPLATE = """
### Context - Generate Column Description for Database, to give users an easier
time understanding what data is present in the column.

Database Schema Details:
""
{database_schema}
""

Here is example data from the table {table}: ""

{example_data}

Here is up to 10 possible unique values for the column {column} from the table
{table}:

{unique_data}

""

### Task
Generate a precise description for the {column} column in the {table} table.
Your description should include:
- Primary purpose of the column. If the details in the schema do not suffice
to ascertain what the data is, return: "Not enough information to make a
valid prediction."
Optionally, your description could also include:
- Additional useful information (if apparent from the schema), formatted as
a new sentence, but never more than one. If no useful information is
available or if the details in the schema do not suffice to ascertain useful
details, return nothing.

### Requirements
- Focus solely on confirmed details from the provided schema.
- Keep the description concise and factual.
- Exclude any speculative or additional commentary.
- DO NOT return the phrase "in the {table} table" in your description.
This very important.

DO NOT return anything else except the generated column description.
This is very important. The answer should be only the generated text aimed at
describing the column.
"""

MAX_VALUE_CHARS = 200  # long values are truncated in the prompt


def q(name: str) -> str:
    """Quote a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def fmt(value) -> str:
    s = "NULL" if value is None else str(value)
    return s if len(s) <= MAX_VALUE_CHARS else s[:MAX_VALUE_CHARS] + "...<truncated>"


def list_objects(con):
    """Return [(table_name, kind)] for user tables and views in schema 'main'."""
    rows = con.execute(
        """
        SELECT table_name, 'table' FROM duckdb_tables()
        WHERE schema_name = 'main' AND NOT internal
        UNION ALL
        SELECT view_name, 'view' FROM duckdb_views()
        WHERE schema_name = 'main' AND NOT internal
        ORDER BY 1
        """
    ).fetchall()
    return rows


def list_columns(con, table):
    return con.execute(
        """
        SELECT column_name, data_type FROM duckdb_columns()
        WHERE schema_name = 'main' AND table_name = ?
        ORDER BY column_index
        """,
        [table],
    ).fetchall()


def build_schema(con, objects):
    parts = []
    for table, kind in objects:
        cols = ",\n".join(f"  {c} {t}" for c, t in list_columns(con, table))
        parts.append(f"{kind.upper()} {table} (\n{cols}\n)")
    return "\n\n".join(parts)


def example_data(con, table, n_rows):
    cur = con.execute(f"SELECT * FROM {q(table)} LIMIT {int(n_rows)}")
    header = [d[0] for d in cur.description]
    rows = cur.fetchall()
    lines = [" | ".join(header)]
    lines += [" | ".join(fmt(v) for v in row) for row in rows]
    return "\n".join(lines)


def unique_data(con, table, column, n_values):
    rows = con.execute(
        f"SELECT DISTINCT {q(column)} FROM {q(table)} "
        f"WHERE {q(column)} IS NOT NULL LIMIT {int(n_values)}"
    ).fetchall()
    return "\n".join(fmt(r[0]) for r in rows) if rows else "(no non-null values)"


def ask_llm(client, model, prompt, retries=5):
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:  # network / rate-limit errors
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"    LLM error ({e}); retry {attempt}/{retries} in {wait}s")
            time.sleep(wait)


def main():
    repo = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    dataset_paths.add_argument(p)
    p.add_argument("--db", help="default: data/duckdb_<dataset>/<dataset>_raw.duckdb")
    p.add_argument("--model", default="gpt-6.1-sol")
    p.add_argument("--output", help="default: preprocessing/output/<dataset>/column_descriptions.json")
    p.add_argument("--sample-rows", type=int, default=5)
    p.add_argument("--unique-values", type=int, default=10)
    p.add_argument("--tables", nargs="*", help="only these tables (default: all)")
    p.add_argument("--overwrite", action="store_true", help="regenerate existing descriptions")
    p.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    args = p.parse_args()
    ds = dataset_paths.paths(args.dataset)
    args.db = args.db or str(ds.db)
    args.output = args.output or str(ds.column_descriptions)

    load_dotenv(repo / ".env")
    con = duckdb.connect(args.db, read_only=True)

    objects = list_objects(con)
    if args.tables:
        wanted = set(args.tables)
        targets = [o for o in objects if o[0] in wanted]
    else:
        targets = objects
    schema = build_schema(con, objects)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    # Same provider and key as the pipeline (src/llm/providers.py)
    client, api_model = (None, args.model) if args.dry_run else providers.openai_client(args.model)

    for table, kind in targets:
        print(f"{kind} {table}")
        examples = example_data(con, table, args.sample_rows)
        table_res = results.setdefault(table, {})
        for column, _ in list_columns(con, table):
            if column in table_res and not args.overwrite:
                print(f"  {column}: already done, skipping")
                continue
            prompt = PROMPT_TEMPLATE.format(
                database_schema=schema,
                table=table,
                column=column,
                example_data=examples,
                unique_data=unique_data(con, table, column, args.unique_values),
            )
            if args.dry_run:
                print(prompt)
                return
            desc = ask_llm(client, api_model, prompt)
            table_res[column] = desc
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
            print(f"  {column}: {desc}")

    con.close()
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
