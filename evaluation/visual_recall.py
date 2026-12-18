"""Visual evidence retrieval: Recall without a fixed K.

Every question has exactly one ground-truth image. A question scores 1 if that image is in the
set of images the system retrieved (any order), else 0. Nothing retrieved scores 0.

  Recall     = questions whose ground-truth image was retrieved / number of gold questions * 100
  Avg images = distinct retrieved images per question, averaged over all gold questions
               (questions with zero retrieved images included)

Answer correctness plays no role. The agentic system is excluded.

Retrieved images per approach:
  text-to-SQL_duckdb  the image selected by llm_first (`picked_image`).
  query_driven_rag    all image nodes in the initial graph, whichever of the three searches added
                      them (image search incl. its CLIP fallback, question vs. descriptions, named
                      entities). Read from `first_entity` in the per-question logs: the exact node
                      list the initial graph is built from. `picked_image` is not used: it covers
                      only the image search, misses CLIP fallbacks and still lists discarded picks.
                      Images added by later graph expansion are not in `first_entity`.
  fif_rag             the images among the evidence components given to the answering model
                      (`picked_image`).

Two images are the same if image folder and file name are the same (DBIMG07589/google_24.jpg);
anything before that in a path, and the gold "image:" prefix, is ignored. Copies of the same picture
stored under another folder or file name are different images.

Writes evaluation/output/visual_recall/scores.csv and one per-question .jsonl per run.

  python evaluation/visual_recall.py [--qdr-root ../Query-Driven-Multimodal-GraphRAG]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from predictions import ROOT, Run, find_runs, load_gold, load_jsonl

QUESTION_TYPES = ("point_questions", "filtering_questions")
EXCLUDED = {"agentic_system"}
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "visual_recall"

QDR_ROOT = ROOT.parent / "Query-Driven-Multimodal-GraphRAG"
QDR_INFERENCE = {"DB15K": "db15k_inference", "FB15K_237": "fb15k_inference"}
QDR_OUTPUTS = {"GPT-6 Luna": "outputs_captions", "Mistral Small 3.2": "outputs_captions_mistral"}
QDR_IMAGE_NODE = re.compile(r"\[([^\[\]]+/[^\[\]/]+)\] Bt: IMAGE$")  # "<ENTITY> [<folder>/<file>] Bt: IMAGE"

# Text-to-SQL questions that ran llm_first and returned an answer, but have no recorded image. Scored as
# misses; whether the selected image was the right one is not inferred from the answer.
SQL_REVIEWED = {
    ("DB15K", "point_questions", "GPT-6 Luna"): {
        "point_questions_00116": "selection_not_recorded",
        "point_questions_00159": "selection_not_recorded",
        "point_questions_00180": "selection_not_recorded",
        "point_questions_00192": "selection_not_recorded",
    },
}


def image_id(path: str) -> str:
    """Image folder and file name: "source_knowledge_graphs/DB15K/images/DBIMG07589/google_24.jpg" -> "DBIMG07589/google_24.jpg"."""
    parts = path.removeprefix("image:").split("/")
    if len(parts) < 2 or not all(parts[-2:]):
        raise ValueError(f"not an image path: {path!r}")
    return "/".join(parts[-2:])


def distinct(paths: List[str]) -> List[str]:
    return list(dict.fromkeys(image_id(p) for p in paths))


def sql_images(run: Run, row: dict) -> Tuple[List[str], List[str]]:
    picked = row["picked_image"]
    images = distinct(picked if isinstance(picked, list) else [picked] if picked else [])
    failed = row["error"] not in (None, "", "None")
    flags = ["execution_failed"] if failed else []
    if not images:
        flag = SQL_REVIEWED.get((run.dataset, run.question_type, run.model), {}).get(row["question_id"])
        if not flag and not failed and row["answer"]:
            raise ValueError(f"{run.label} {row['question_id']}: answered without a recorded image; review it")
        flags += [flag] if flag else []
    return images, flags


def qdr_images(log: dict) -> Tuple[List[str], List[str]]:
    paths = []
    for node in log["first_entity"]:
        if node.endswith("Bt: IMAGE"):
            match = QDR_IMAGE_NODE.search(node)
            if not match:
                raise ValueError(f"cannot read the image of node {node!r}")
            paths.append(match.group(1))
    searches = log["A_searches"]
    flags = ["clip_fallback"] if any("picker_error" in s for s in searches) else []
    flags += ["picks_discarded"] if any("selected" in s and s["selected"] is None for s in searches) else []
    return distinct(paths), flags


def fif_images(row: dict) -> Tuple[List[str], List[str]]:
    in_context = sum(cid.startswith("i_") for _, cid in row["answer_context"])
    if in_context != len(row["picked_image"]):
        raise ValueError(f"{row['question_id']}: {in_context} image components but {len(row['picked_image'])} images")
    return distinct(row["picked_image"]), []


def evaluate(run: Run, qdr_root: Path) -> List[dict]:
    results = {r["question_id"]: r for r in load_jsonl(run.path)}
    rows = []
    for record in load_gold(run.dataset, run.question_type):
        qid = record["subgraph_id"]
        (gold_path,) = record["image_ids_used"]  # exactly one ground-truth image
        gold = image_id(gold_path)
        if run.approach == "query_driven_rag":
            log_path = (qdr_root / QDR_INFERENCE[run.dataset] / QDR_OUTPUTS[run.model]
                        / f"{run.question_type}_logs" / f"{qid}.json")
            log = json.loads(log_path.read_text(encoding="utf-8"))
            if log["question"] != record["question"]:
                raise ValueError(f"{log_path}: log belongs to another question")
            images, flags = qdr_images(log)
        elif run.approach == "text-to-SQL_duckdb":
            images, flags = sql_images(run, results[qid])
        else:
            images, flags = fif_images(results[qid])
        rows.append({"question_id": qid, "gold_image": gold, "retrieved_images": images,
                     "n_images": len(images), "hit": int(gold in images), "flags": flags})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qdr-root", type=Path, default=QDR_ROOT,
                        help="Query-Driven GraphRAG repository (its per-question logs are read, never written)")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for question_type in QUESTION_TYPES:
        for run in find_runs(question_type):
            if run.approach in EXCLUDED:
                continue
            rows = evaluate(run, args.qdr_root)
            with open(OUTPUT_DIR / f"{question_type}__{run.label}.jsonl", "w", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            hits, images = sum(r["hit"] for r in rows), sum(r["n_images"] for r in rows)
            flags = Counter(flag for r in rows for flag in r["flags"])
            summary.append({
                "dataset": run.dataset, "question_type": question_type, "approach": run.approach,
                "model": run.model, "n_gold": len(rows), "hits": hits,
                "recall": round(100 * hits / len(rows), 2), "avg_images": round(images / len(rows), 3),
                "n_without_images": sum(not r["n_images"] for r in rows),
                "flags": "; ".join(f"{k}={v}" for k, v in sorted(flags.items())),
            })
            s = summary[-1]
            print(f"{run.dataset:10} {question_type:20} {run.approach:20} {run.model:18} Recall = {s['recall']:6.2f}%  "
                  f"({hits}/{len(rows)})  avg images = {s['avg_images']:.2f}  none = {s['n_without_images']}  {s['flags']}")
    with open(OUTPUT_DIR / "scores.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
