"""Point questions: Normalised Exact Match (EM).

For each point question the prediction (after extraction, see predictions.py) is normalised
element by element with normalization.normalize_answer, empty elements are dropped and
duplicates collapsed:
  - exactly one distinct answer: 1 if it equals the normalised gold answer, else 0;
  - several distinct answers, no answer, or no prediction at all: 0.

  EM = correct / number of gold questions * 100

Writes evaluation/output/point_questions/scores.csv and one per-question .jsonl per run.

  python evaluation/point_questions_em.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, List, Optional

from normalization import normalize_answer
from predictions import find_runs, gold_is_fb_fractional_year, load_gold, load_predictions

QUESTION_TYPE = "point_questions"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / QUESTION_TYPE


def score_point(prediction: Optional[List[Any]], gold: Any, fb_fractional_year: bool = False) -> dict:
    gold_norm = normalize_answer(gold, fb_fractional_year)
    if prediction is None:
        return {"status": "no_prediction", "score": 0, "gold_norm": gold_norm, "pred_norm": None}
    distinct = sorted({n for n in (normalize_answer(p, fb_fractional_year) for p in prediction) if n})
    if not distinct:
        status, score = "empty_answer", 0
    elif len(distinct) > 1:
        status, score = "multiple_answers", 0
    else:
        score = int(distinct[0] == gold_norm)
        status = "match" if score else "mismatch"
    return {"status": status, "score": score, "gold_norm": gold_norm, "pred_norm": distinct}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for run in find_runs(QUESTION_TYPE):
        gold = load_gold(run.dataset, QUESTION_TYPE)
        predictions = load_predictions(run, gold, split_mode="none")
        rows = []
        for record in gold:
            qid = record["subgraph_id"]
            prediction = predictions.get(qid)
            result = score_point(prediction, record["answer"], gold_is_fb_fractional_year(run.dataset, record))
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
        print(f"{run.dataset:10} {run.approach:20} {run.model:18} EM = {summary[-1]['score']:6.2f}%  ({correct}/{len(gold)})")
    with open(OUTPUT_DIR / "scores.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
