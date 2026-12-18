"""
Write LILaC step-5 crops to disk from the saved detections (no model calls; rerunnable, skips existing).

    <fif_dir>/crops/<image folder>/<image stem>/<n>_<class>.png      (fif_dir of config/dataset/<dataset>/_base.yaml)

Source images are read from <data_dir>/images/<image folder>/<file> (data_dir of the dataset config), so the
absolute paths stored in detections.jsonl on the machine that ran the detection are not needed.

Example:
    python scripts/kg/make_crops.py --dataset fb15k237
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.algorithm.fif.data_structure.kg_graph.crops import iter_detections, lilac_crop_boxes, crop_path  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.config import kg_config, kg_datasets  # noqa: E402


def source_image(data_dir: str, stored_path: str) -> str:
    """The detected image inside this machine's <data_dir>/images/<image folder>/<file>.
    Falls back to the path stored in detections.jsonl when it is not there."""
    folder = os.path.basename(os.path.dirname(stored_path))            # DBIMG07589 / FBIMG00765
    local = os.path.join(data_dir, "images", folder, os.path.basename(stored_path))
    return local if os.path.exists(local) else stored_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--data-dir", default=None, help="default: data_dir of the dataset config (holds images/)")
    ap.add_argument("--fif-dir", default=None, help="default: fif_dir of the dataset config")
    args = ap.parse_args()
    args.data_dir = args.data_dir or kg_config(args.dataset)["data_dir"]
    args.fif_dir = args.fif_dir or kg_config(args.dataset)["fif_dir"]

    from PIL import Image
    from tqdm import tqdm

    written = skipped = failed = 0
    for rec in tqdm(list(iter_detections(args.fif_dir)), desc="crops"):
        boxes = lilac_crop_boxes(rec["raw"])
        todo = [(n, cls, box) for n, cls, box in boxes
                if not os.path.exists(crop_path(args.fif_dir, rec["image_path"], n, cls))]
        skipped += len(boxes) - len(todo)
        if not todo:
            continue
        src = source_image(args.data_dir, rec["image_path"])
        try:
            img = Image.open(src).convert("RGB")
        except Exception as exc:
            print(f"[make_crops] cannot open {src}: {exc}")
            failed += len(todo)
            continue
        for n, cls, box in todo:
            out = crop_path(args.fif_dir, rec["image_path"], n, cls)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            img.crop(tuple(box)).save(out)
            written += 1
    print(f"[make_crops] {written} written, {skipped} already there, {failed} failed")


if __name__ == "__main__":
    main()
