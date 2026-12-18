"""Filtering questions: Normalised Set Exact Match.

Every element of the predicted and gold answer lists is normalised with
normalization.normalize_answer (empty elements dropped); both lists become sets, so order and
duplicates are ignored. A question scores 1 only when the two sets are identical: a missing or an
extra answer scores 0, as does no prediction at all.

  Set EM = correct / number of gold questions * 100

Answers that hold several entities in one string are split into elements with the KG entity
dictionary (answer_splitting.py): Query-Driven RAG free text always, and a list element of any
other system only if it is not itself an entity name and all its parts are. `--split plain|none`
use simpler splitting without the dictionary, for comparison only.

Writes evaluation/output/filtering_questions/scores.csv and one per-question .jsonl per run.

  python evaluation/filtering_questions_set_em.py [--split kg|plain|none]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, List, Optional

from normalization import normalize_answer
from predictions import find_runs, load_gold, load_predictions

QUESTION_TYPE = "filtering_questions"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / QUESTION_TYPE


def normalized_set(values: List[Any]) -> set:
    return {n for n in (normalize_answer(v) for v in values) if n}


def score_filtering(prediction: Optional[List[Any]], gold: List[Any]) -> dict:
    gold_set = normalized_set(gold)
    if prediction is None:
        return {"status": "no_prediction", "score": 0, "gold_norm": sorted(gold_set), "pred_norm": None}
    pred_set = normalized_set(prediction)
    if pred_set == gold_set:
        status = "match"
    elif not pred_set:
        status = "empty_answer"
    elif pred_set < gold_set:
        status = "missing_answers"
    elif pred_set > gold_set:
        status = "extra_answers"
    else:
        status = "mismatch"
    return {"status": status, "score": int(pred_set == gold_set),
            "gold_norm": sorted(gold_set), "pred_norm": sorted(pred_set)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["kg", "plain", "none"], default="kg",
                        help="how multi-entity answer strings are split into elements")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for run in find_runs(QUESTION_TYPE):
        gold = load_gold(run.dataset, QUESTION_TYPE)
        predictions = load_predictions(run, gold, split_mode=args.split)
        rows = []
        for record in gold:
            qid = record["subgraph_id"]
            prediction = predictions.get(qid)
            result = score_filtering(prediction, record["answer"])
            rows.append({"question_id": qid, "gold": record["answer"], "prediction": prediction, **result})
        with open(OUTPUT_DIR / f"{run.label}.jsonl", "w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        correct = sum(r["score"] for r in rows)
        summary.append({
            "dataset": run.dataset, "approach": run.approach, "model": run.model,
            "n_gold": len(gold), "n_predicted": sum(p is not None for p in predictions.values()),
            "correct": correct, "score": round(100 * correct / len(gold), 2),
        })
        print(f"{run.dataset:10} {run.approach:20} {run.model:18} Set EM = {summary[-1]['score']:6.2f}%  ({correct}/{len(gold)})")
    with open(OUTPUT_DIR / "scores.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
