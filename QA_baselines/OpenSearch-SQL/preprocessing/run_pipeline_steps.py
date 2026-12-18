"""
Run the pipeline step by step on one question from a questions file (default point_questions.jsonl).

Steps so far:
  1. generate_db_schema  (reads the cached data/duckdb_<dataset>/db_schema.json, no LLM call)
  2. extract_col_value   (LLM picks relevant columns + values, using our 5 examples)
  3. extract_query_noun  (LLM lists the question's nouns; merged with the step-2 values)
  4. column_retrieve_and_other_info  (finds matching stored values + columns, foreign keys,
     and asks the LLM what the SELECT should return); needs
     column_retrieval_preprocessing.py to have been run once
  5. candidate_generate  (LLM writes n candidate SQLs, using our 5 full examples + Flock notes)
  6. align_correct       (alignment checks, then runs the SQL on DuckDB + Flock;
                          the LLM correction loop is switched off)
One candidate only, so no vote. The result is saved to
<benchmark repo>/results/<GRAPH>/<questions file>/text-to-SQL_duckdb/<questions file>_results_<model>.jsonl
(e.g. results/DB15K/point_questions/text-to-SQL_duckdb/point_questions_results_gpt_6_luna_single.jsonl),
where the evaluation scripts read it.

Each question is logged to Langfuse (keys from .env) as one trace named
"OpenSearch-SQL inference <questions kind> <id>", holding a single generation with
the end-to-end tokens and cost; images, time and a per-step breakdown are in its metadata.

Usage:
  uv run --no-project -p 3.12 --with-requirements preprocessing/requirements.txt \
      preprocessing/run_pipeline_steps.py --dataset db15k --index 0
"""

import argparse
import json
import os
import time
from contextlib import nullcontext
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from pipeline.pipeline_manager import PipelineManager       # noqa: E402
from runner.database_manager import DatabaseManager         # noqa: E402
from runner.logger import Logger                            # noqa: E402
from pipeline.generate_db_schema import generate_db_schema  # noqa: E402
from pipeline.extract_col_value import extract_col_value    # noqa: E402
from pipeline.extract_query_noun import extract_query_noun  # noqa: E402
from pipeline.column_retrieve_and_other_info import column_retrieve_and_other_info  # noqa: E402
from pipeline.candidate_generate import candidate_generate  # noqa: E402
from pipeline.align_correct import align_correct            # noqa: E402
from runner.check_and_correct import sql_raw_parse          # noqa: E402
from runner import tracking                                 # noqa: E402
import dataset_paths                                             # noqa: E402

TAGS = ["OpenSearch-SQL inference"]  # + question kind, model and question id


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    dataset_paths.add_argument(p)
    p.add_argument("--questions", help="default: <benchmark repo>/qa_generation_outputs/<GRAPH>/generated_questions/gpt-6.1-sol/point_questions.jsonl")
    p.add_argument("--index", type=int, default=0, help="which question (0 = first line)")
    p.add_argument("--db", help="default: data/duckdb_<dataset>/<dataset>_raw.duckdb")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--flock-model", help="model for Flock's image calls inside the SQL (default: --model)")
    p.add_argument("--out", default=None,
                   help="default: <benchmark repo>/results/<GRAPH>/<questions file>/text-to-SQL_duckdb/<questions file>_results_<model>.jsonl")
    p.add_argument("--fewshot",
                   help="few-shot examples (default: preprocessing/output/<dataset>/fewshot_examples_single.json)")
    args = p.parse_args()
    ds = dataset_paths.paths(args.dataset)
    args.questions = args.questions or str(ds.test_questions / "point_questions.jsonl")
    args.db = args.db or str(ds.db)
    args.fewshot = args.fewshot or str(ds.out / "fewshot_examples_single.json")
    if args.out is None:  # e.g. point_questions + gpt-6.1-sol -> point_questions_results_gpt_6-1_sol.jsonl
        tag = args.model.replace("-", "_").replace(".", "-")
        if "single" in Path(args.fewshot).stem:  # keep results of the two example sets apart
            tag += "_single"
        kind = Path(args.questions).stem  # point_questions / filtering_questions
        args.out = str(ds.results / kind / dataset_paths.APPROACH / f"{kind}_results_{tag}.jsonl")

    # Image paths (source_knowledge_graphs/<graph>/images/...) are relative to the benchmark
    # repository root, so run from there; make the path arguments absolute first.
    for name in ("questions", "db", "fewshot", "out"):
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    os.chdir(dataset_paths.BENCH_REPO)
    os.environ["FLOCK_MODEL"] = args.flock_model or args.model  # Flock's image calls (default: pipeline model)
    q = json.loads(Path(args.questions).read_text().splitlines()[args.index])
    db_path = Path(args.db).resolve()
    db_root, db_id = db_path.parent, db_path.stem

    PipelineManager({
        "generate_db_schema": {"engine": args.model,
                               "column_descriptions": str(ds.column_descriptions)},
        "extract_col_value": {"engine": args.model, "temperature": 0.0, "fewshot_file": args.fewshot},
        "extract_query_noun": {"engine": args.model, "temperature": 0.0, "skip_visual": True},
        "column_retrieve_and_other_info": {"engine": args.model, "temperature": 0.3, "top_k": 10,
                                           "bert_model": "BAAI/bge-large-en-v1.5", "device": "cpu"},
        "candidate_generate": {"engine": args.model, "temperature": 0.7, "n": 1,
                               "return_question": "True", "single": "False",
                               "fewshot_file": args.fewshot, "flock": True,
                               "dbms": "DuckDB (with the Flock extension)",
                               "schema_rule": ds.schema_rule},
        "align_correct": {"engine": args.model, "n": 1, "bert_model": "BAAI/bge-large-en-v1.5",
                          "device": "cpu", "align_methods": "style_align+function_align+agent_align",
                          "fewshot_file": args.fewshot, "dbms": "DuckDB (with the Flock extension)",
                          "correct": False, "exec_timeout": ds.exec_timeout},
    })
    DatabaseManager(db_mode="dev", db_root_path=str(db_root), db_id=db_id)
    # gpt-6-luna logs stay in run_logs/; other models get their own subfolder so nothing is overwritten
    run_logs = ds.run_logs if args.model == "gpt-6-luna" else ds.run_logs / args.model.replace("-", "_").replace(".", "-")
    Logger(db_id=db_id, question_id=q["subgraph_id"],
           result_directory=str(run_logs))

    task = SimpleNamespace(db_id=db_id, question_id=q["subgraph_id"], question=q["question"],
                           raw_question=q["question"], evidence="")
    history = []
    state = {"keys": {"task": task, "execution_history": history}}
    steps = (generate_db_schema, extract_col_value, extract_query_noun,
             column_retrieve_and_other_info, candidate_generate, align_correct)

    tracking.reset()  # no parent span set: only the one per-question entry goes to Langfuse
    lf = tracking.langfuse()
    if lf is None:
        print("Langfuse keys not set: tracking locally only")
    from langfuse import propagate_attributes
    num = q["subgraph_id"].rsplit("_", 1)[-1]
    kind = Path(args.questions).stem.replace("_", " ")  # e.g. "point questions", "filtering questions"
    name = f"OpenSearch-SQL inference {kind} {num}"
    # One generation per question, holding the end-to-end totals (tokens, cost)
    root_cm = lf.start_as_current_observation(
        name=name, as_type="generation", model=args.model,
        input={"question_id": q["subgraph_id"], "question": q["question"]}) if lf else nullcontext()
    start = time.time()
    with root_cm as root, (propagate_attributes(
            trace_name=name, tags=TAGS + [kind, args.model, q["subgraph_id"]],
            metadata={"question_id": q["subgraph_id"], "question_mode": kind,
                      "model": args.model}) if lf else nullcontext()):
        failed = None
        for step in steps:
            step(state)
            if history[-1]["status"] != "success":
                failed = f"{step.__name__} failed: {history[-1]['error']}"
                break
        elapsed = time.time() - start
        totals = tracking.totals()
        if root is not None:  # update before the root closes
            if failed:
                output = {"error": failed}
            else:
                v = history[5]["vote"][0]
                output = {"answer": sorted(str(x) for row in v["answer"] for x in row), "sql": v["sql"],
                          "error": v.get("error"), "picked_image": tracking.picked_image()}
            usage, cost = tracking.usage_and_cost()
            root.update(output=output, usage_details=usage, cost_details=cost,
                        level="ERROR" if failed or (not failed and history[5]["vote"][0].get("error")) else None,
                        metadata={"description": f"OpenSearch-SQL inference on {kind} with {args.model} "
                                                 "(DuckDB + Flock)", "golden_answer": q["answer"],
                                  "end_to_end_time_s": round(elapsed, 1), **totals,
                                  "by_step": tracking.by_step()})
    if failed:
        if lf: lf.flush()
        sys.exit(failed)

    print(f"Question: {q['question']}\nGolden answer: {q['answer']}\n")
    print("== extract_col_value\n" + history[1]["key_col_des_raw"].strip())
    print("\n== extract_query_noun")
    print("col:   ", history[2]["col"])
    print("values:", history[2]["values"])
    r = history[3]
    print("\n== column_retrieve_and_other_info")
    print("L_values (matched stored values):")
    for v in r["L_values"]:
        print("  ", v)
    print("foreign_keys:", r["foreign_keys"])
    print("q_order:", r["q_order"])
    print("column:\n" + r["column"])

    print("\n== candidate_generate")
    for i, c in enumerate(history[4]["SQL"], 1):
        print(f"--- candidate {i}\n{c.strip()}\n")

    v = history[5]["vote"][0]
    candidate = sql_raw_parse(history[4]["SQL"][0], False)[0]
    answer = sorted(str(x) for row in v["answer"] for x in row)
    result = {
        "question_id": q["subgraph_id"],
        "model": args.model,
        "question": q["question"],
        "golden_answer": q["answer"],
        "answer": answer,
        "error": v.get("error"),  # None if the SQL ran; else why it failed (answer is then empty)
        "picked_image": tracking.picked_image(),  # image chosen by llm_first (None if none passed llm_filter)
        "end_to_end_time_s": round(elapsed, 1),
        "sql_exec_time_s": round(v["time_cost"], 1),
        **totals,
        "by_step": tracking.by_step(),  # tokens, LLM calls and cost per pipeline step
        "changed_by_alignment": " ".join(candidate.split()) != " ".join(v["align_sql"].split()),
        "candidate_sql": candidate,
        "final_sql": v["sql"],
    }
    print("== align_correct")
    print("changed by alignment:", result["changed_by_alignment"])
    print("final SQL:\n" + result["final_sql"])
    print(f"\nanswer: {answer}   golden: {q['answer']}")
    print("totals:", json.dumps({k: result[k] for k in ["end_to_end_time_s", "sql_exec_time_s", *totals]}, indent=1))
    out = Path(args.out)  # one line per question; a rerun replaces that question's line
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    rows = [r for r in rows if r["question_id"] != result["question_id"]] + [result]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"Saved to {out}")
    if root is not None:  # after saving: a Langfuse network error mustn't lose the result
        try:
            lf.flush()
            print("Langfuse trace:", lf.get_trace_url(trace_id=root.trace_id))
        except Exception as e:
            print(f"Langfuse warning: {e!r}")


if __name__ == "__main__":
    main()
