"""
Turn our example questions + their working Flock SQL into few-shot examples,
the same way the repo did for BIRD (src/database_process/prepare_train_queries.py).

For each question it calls the repo's own `fewshot_parse` (prompt
`prompts_fewshot_parse2` in src/llm/all_prompt.py) with the question and SQL.
Evidence is left empty, since our test questions have none.

Output (preprocessing/output/<dataset>/fewshot_examples.json):
  examples:        per question: question, sql, parse (for SQL generation), extract
  extract_prompt:  the extract examples joined in the format extract_col_value reads
  questions_prompt: the parse examples joined in the format candidate_generate reads

Usage:
  uv run --no-project -p 3.12 --with-requirements preprocessing/requirements.txt \
      preprocessing/fewshot_generation.py
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from llm.model import model_chose  # noqa: E402
from runner.logger import Logger   # noqa: E402
import dataset_paths                    # noqa: E402

EXTRACT_HEAD = "/* Some extract examples are provided based on similar problems: */"
PROMPT_HEAD = "/* Some SQL examples are provided based on similar problems: */"
QUESTION_HEAD = "/* Answer the following: "


def clean_sql(sql):
    """Drop -- comments (they mention the golden answer) and blank lines."""
    lines = [re.sub(r"\s*--.*$", "", l) for l in sql.splitlines()]
    return "\n".join(l for l in lines if l.strip())


def sql_values(sql):
    """String literals the SQL filters on, minus Flock plumbing (prompts, model name, JSON paths)."""
    vals = re.findall(r"'((?:''|[^'])*)'", sql)
    # Flock arguments: struct keys and fixed settings, not values from the data
    skip = {"vision", "image", "path", "model_name", "prompt", "context_columns", "data", "type", "name"}
    out = []
    for v in vals:
        if v in skip or v.startswith("Question:") or v.startswith("$") or v in out:
            continue
        out.append(v)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    dataset_paths.add_argument(p)
    p.add_argument("--questions", help="default: questions/<dataset>/example_point_questions.jsonl")
    p.add_argument("--sql-dir", help="default: examples/<dataset>/flock_sql")
    p.add_argument("--out", help="default: preprocessing/output/<dataset>/fewshot_examples.json")
    p.add_argument("--model", default="gpt-6.1-sol")
    args = p.parse_args()
    ds = dataset_paths.paths(args.dataset)
    args.questions = args.questions or str(ds.questions / "example_point_questions.jsonl")
    args.sql_dir = args.sql_dir or str(ds.examples / "flock_sql")
    args.out = args.out or str(ds.out / "fewshot_examples.json")

    Logger(db_id=ds.db.stem, question_id="fewshot", result_directory=str(ds.run_logs))
    llm = model_chose("prepare_train_queries", args.model)

    examples = []
    for line in Path(args.questions).read_text().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        sql_file = Path(args.sql_dir) / f"{q['subgraph_id']}.sql"
        if not sql_file.exists():
            print(f"skip {q['subgraph_id']}: no SQL file")
            continue
        sql = clean_sql(sql_file.read_text())
        sql_one_line = " ".join(sql.split())  # the repo's examples keep SQL on one line

        for attempt in range(3):
            try:
                content = llm.fewshot_parse(q["question"], "", sql_one_line)
                reason = re.search("#reason:.*", content).group()
                columns = re.search("#columns:.*", content).group()
                break
            except Exception as e:
                print(f"{q['subgraph_id']}: attempt {attempt + 1} failed ({e})")
        else:
            sys.exit(f"{q['subgraph_id']}: giving up")

        values = ", ".join(f'"{v}"' for v in sql_values(sql))
        examples.append({
            "question_id": q["subgraph_id"],
            "question": q["question"],
            "sql": sql_one_line,
            "parse": content.strip() + "\n#SQL: " + sql_one_line,
            "extract": f"{reason}\n{columns}\n#values: {values}",
        })
        print(f"===== {q['subgraph_id']}\n{examples[-1]['extract']}\n")

    extract_prompt = EXTRACT_HEAD + "".join(
        f"\n{QUESTION_HEAD}{e['question']} */\n{e['extract']}\n" for e in examples).rstrip("\n")
    questions_prompt = PROMPT_HEAD + "".join(
        f"\n{QUESTION_HEAD}{e['question']} */\n{e['parse']}\n" for e in examples).rstrip("\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"examples": examples, "extract_prompt": extract_prompt,
                               "questions_prompt": questions_prompt}, indent=4, ensure_ascii=False))
    print(f"Saved {len(examples)} examples to {out}")


if __name__ == "__main__":
    main()
