"""Computational efficiency: median end-to-end inference time and failure rate.

Both are computed per approach and model over all attempted questions, including failed ones,
pooled across the available datasets and question types (the median is taken over the pooled
questions, not averaged over runs):

  Median time  = median of the recorded end-to-end seconds per question
  Failure rate = unanswered questions / attempted questions * 100

Unanswered is the same definition the accuracy evaluation uses (predictions.load_predictions
returns None): execution failure, timeout, context overflow or missing response. A returned but
empty or "unknown" answer counts as answered.

Times are `end_to_end_time_s`, or `duration_ms` / 1000 from the agentic system's result.json.
`sql_exec_time_s` is not used: it holds the placeholder 100000 for failed SQL queries.

The agentic system with Mistral was run on DB15K only, so its values cover 400 questions, not 800.

Writes evaluation/output/efficiency/scores.csv and per_question.csv.

  python evaluation/efficiency.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Dict, List

from predictions import APPROACHES, MODELS, Run, find_runs, load_gold, load_jsonl, load_predictions

QUESTION_TYPES = ("point_questions", "filtering_questions")
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "efficiency"


def load_times(run: Run, gold: List[dict]) -> Dict[str, float]:
    """gold subgraph_id -> recorded end-to-end seconds."""
    if run.approach != "agentic_system":
        return {row["question_id"]: float(row["end_to_end_time_s"]) for row in load_jsonl(run.path)}
    by_question = {g["question"].strip(): g["subgraph_id"] for g in gold}
    times = {}
    for folder in sorted(p for p in run.path.iterdir() if p.is_dir() and p.name.isdigit()):
        question = (folder / "question.txt").read_text(encoding="utf-8").strip()
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        times[by_question[question]] = result["duration_ms"] / 1000
    return times


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pooled = defaultdict(list)
    for question_type in QUESTION_TYPES:
        for run in find_runs(question_type):
            gold = load_gold(run.dataset, question_type)
            # the split mode only affects how an answer is split, never whether there is one
            predictions, times = load_predictions(run, gold, split_mode="none"), load_times(run, gold)
            ids = {g["subgraph_id"] for g in gold}
            if set(predictions) != ids or set(times) != ids:
                raise ValueError(f"{run.label} {question_type}: not every question has exactly one record")
            for g in gold:
                qid = g["subgraph_id"]
                if not (math.isfinite(times[qid]) and times[qid] > 0):
                    raise ValueError(f"{run.label} {qid}: invalid time {times[qid]}")
                pooled[(run.approach, run.model)].append({
                    "approach": run.approach, "model": run.model, "dataset": run.dataset,
                    "question_type": question_type, "question_id": qid,
                    "time_s": times[qid], "failed": int(predictions[qid] is None),
                })
    summary = []
    for approach in APPROACHES:
        for model in MODELS.values():
            rows = pooled.get((approach, model))
            if not rows:
                continue
            failed = sum(r["failed"] for r in rows)
            summary.append({
                "approach": approach, "model": model,
                "datasets": "; ".join(dict.fromkeys(r["dataset"] for r in rows)), "n_questions": len(rows),
                "median_time_s": round(median(r["time_s"] for r in rows), 3),
                "n_failed": failed, "failure_rate": round(100 * failed / len(rows), 3),
            })
            s = summary[-1]
            print(f"{approach:20} {model:18} median time = {s['median_time_s']:8.2f} s  "
                  f"failure rate = {s['failure_rate']:6.2f}% ({failed}/{len(rows)})  [{s['datasets']}]")
    for name, rows in (("scores.csv", summary), ("per_question.csv", [r for v in pooled.values() for r in v])):
        with open(OUTPUT_DIR / name, "w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
