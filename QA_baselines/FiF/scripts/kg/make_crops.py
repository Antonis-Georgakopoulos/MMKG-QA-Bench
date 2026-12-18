"""
Write LILaC step-5 crops to disk from the saved detections (no model calls; rerunnable, skips existing).

    <fif_dir>/crops/<image folder>/<image stem>/<n>_<class>.png      (fif_dir of config/dataset/<dataset>/_base.yaml)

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--fif-dir", default=None, help="default: fif_dir of the dataset config")
    args = ap.parse_args()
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
        try:
            img = Image.open(rec["image_path"]).convert("RGB")
        except Exception as exc:
            print(f"[make_crops] cannot open {rec['image_path']}: {exc}")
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
