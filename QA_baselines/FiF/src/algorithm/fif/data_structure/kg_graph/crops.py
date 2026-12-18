"""
LILaC step-5 crops and step-0/5 summaries for a KG (DB15K, FB15K-237, ...), shared by the graph build and the scripts.

Crop rules are copied from LILaC (src/algorithm/fif/lcg_constructor/step5_add_subimages.py):
    _extract_json_objects on the raw model reply, numbering from 1 in reply order,
    int() coordinates, skip a box when x2 <= x1 or y2 <= y1, PIL crop, saved as "<n>_<class>.png"
    in a folder named after the image.

Files under <fif_dir> (one fif_dir per graph; all produced by scripts/kg/*):
    detections/detections.jsonl   step 5 detections, one record per image   (detect_objects.py)
    summaries/images.jsonl        step 0 whole-image summaries               (summarize_images.py --target images)
    summaries/crops.jsonl         step 5 crop summaries                      (summarize_images.py --target crops)
    crops/<image folder>/<image stem>/<n>_<class>.png                       (make_crops.py)
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterator, List, Optional, Tuple

DETECTIONS_FILE    = os.path.join("detections", "detections.jsonl")
IMAGE_SUMMARY_FILE = os.path.join("summaries", "images.jsonl")
CROP_SUMMARY_FILE  = os.path.join("summaries", "crops.jsonl")
CROPS_DIR          = "crops"


def extract_json_objects(s: str) -> List[dict]:
    """Copy of step5_add_subimages._extract_json_objects (balanced {...} scan)."""
    objs, stack, start_idx = [], [], None
    for i, ch in enumerate(s or ""):
        if ch == "{":
            if not stack:
                start_idx = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
                if not stack and start_idx is not None:
                    try:
                        objs.append(json.loads(s[start_idx:i + 1]))
                    except json.JSONDecodeError:
                        pass
                    start_idx = None
    return objs


def lilac_crop_boxes(raw: str) -> List[Tuple[int, str, List[int]]]:
    """(n, class, [x1, y1, x2, y2]) for every crop LILaC's _detect_worker would save."""
    out = []
    for i, det in enumerate(extract_json_objects(raw), start=1):
        if not isinstance(det, dict):
            continue
        box = det.get("bbox_2d") or det.get("bbox")
        if not box or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(v) for v in box)
        except Exception:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        out.append((i, str(det.get("class", "object")), [x1, y1, x2, y2]))
    return out


def crop_path(fif_dir: str, image_path: str, n: int, cls: str) -> str:
    folder = os.path.basename(os.path.dirname(image_path))             # DBIMG07589 / FBIMG00765
    stem = os.path.splitext(os.path.basename(image_path))[0]          # google_24
    safe_cls = re.sub(r"[/\\\x00]", "_", cls)                          # only what a filename can't hold
    return os.path.join(fif_dir, CROPS_DIR, folder, stem, f"{n}_{safe_cls}.png")


def iter_detections(fif_dir: str) -> Iterator[dict]:
    path = os.path.join(fif_dir, DETECTIONS_FILE)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def load_crops(fif_dir: str) -> Dict[Tuple[str, str], List[dict]]:
    """(entity, image cid) -> [{"n", "class", "bbox", "path"}] in detection order. Empty before detection has run."""
    out: Dict[Tuple[str, str], List[dict]] = {}
    if not os.path.exists(os.path.join(fif_dir, DETECTIONS_FILE)):
        return out
    for rec in iter_detections(fif_dir):
        out[(rec["id"][0], rec["id"][1])] = [
            {"n": n, "class": cls, "bbox": box, "path": crop_path(fif_dir, rec["image_path"], n, cls)}
            for n, cls, box in lilac_crop_boxes(rec["raw"])
        ]
    return out


def _load_summaries(path: str, key_len: int) -> Dict[tuple, str]:
    out: Dict[tuple, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[tuple(rec["id"][:key_len])] = rec["summary"]
    return out


def load_image_summaries(fif_dir: str) -> Dict[Tuple[str, str], str]:
    return _load_summaries(os.path.join(fif_dir, IMAGE_SUMMARY_FILE), 2)


def load_crop_summaries(fif_dir: str) -> Dict[Tuple[str, str, int], str]:
    return _load_summaries(os.path.join(fif_dir, CROP_SUMMARY_FILE), 3)
