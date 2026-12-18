"""
Where each dataset's files live. Every script takes --dataset (db15k or fb15k)
and gets its default paths from here:

  data/duckdb_<ds>/<ds>_raw.duckdb   the database (+ db_schema.json, emb/, data_preprocess/)
  questions/<ds>/                    example_* questions (few-shot examples)
  <benchmark repo>/qa_generation_outputs/<GRAPH>/generated_questions/<QUESTIONS_MODEL>/
                                     the benchmark's {point,filtering}_questions.jsonl
  examples/<ds>/flock_sql*/          hand-written Flock SQL for the example questions
  preprocessing/output/<ds>/         column descriptions, few-shot files, logs
  <benchmark repo>/results/<GRAPH>/<kind>_questions/text-to-SQL_duckdb/
                                     inference results, where the evaluation reads them
"""

from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
DATASETS = ["db15k", "fb15k"]

# The benchmark's questions live in the MMKG-QA-Bench repo, two levels above this baseline.
BENCH_REPO = REPO.parent.parent
GRAPH_NAME = {"db15k": "DB15K", "fb15k": "FB15K-237"}
QUESTIONS_MODEL = "gpt-6.1-sol"  # the model folder the question generation wrote to
RESULTS_NAME = {"db15k": "DB15K", "fb15k": "FB15K_237"}  # graph folder names under results/
APPROACH = "text-to-SQL_duckdb"  # this baseline's folder under results/<GRAPH>/<kind>_questions/

# SQL execution time limit (s). FB15K has an image folder for every entity, so some questions
# have up to ~8k candidate images, which can't finish within DB15K's 900 s.
EXEC_TIMEOUT = {"db15k": 900, "fb15k": 3600}

# Rule 2 of the Flock SQL prompt, per dataset (None keeps the template's own, written for DB15K).
SCHEMA_RULE = {
    "db15k": None,
    "fb15k": ("Relations are Freebase paths in relations.uri (e.g. '/location/us_county/county_seat'); "
              "relations.name is only their last part and is not unique, so filter on relations.uri "
              "(entity_triples.relation holds the same path). Attributes in numerical_triples.attribute are "
              "full URIs (e.g. 'http://rdf.freebase.com/ns/people.person.date_of_birth'). Dates are stored in "
              "value_num as fractional years (1948.75 is about October 1948), so compare years on value_num."),
}


def paths(ds):
    out = REPO / "preprocessing/output" / ds
    return SimpleNamespace(
        db=REPO / f"data/duckdb_{ds}/{ds}_raw.duckdb",
        questions=REPO / "questions" / ds,  # example_* questions only
        test_questions=BENCH_REPO / "qa_generation_outputs" / GRAPH_NAME[ds] / "generated_questions" / QUESTIONS_MODEL,
        examples=REPO / "examples" / ds,
        out=out,
        results=BENCH_REPO / "results" / RESULTS_NAME[ds],  # + <kind>_questions/APPROACH/
        run_logs=out / "run_logs",
        column_descriptions=out / "column_descriptions.json",
        schema_rule=SCHEMA_RULE[ds],
        exec_timeout=EXEC_TIMEOUT[ds],
    )


def add_argument(p):
    p.add_argument("--dataset", choices=DATASETS, default="db15k",
                   help="sets the default paths (default: db15k)")
