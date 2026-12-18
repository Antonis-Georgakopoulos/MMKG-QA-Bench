"""
Object detection on every image of a KG (DB15K, FB15K-237, ...; LILaC step-5 style), via an OpenAI-compatible endpoint.

Paths default to the graph's fif_dir (config/dataset/<dataset>/_base.yaml): reads
<fif_dir>/serializations/image.json (from embed_kg.py --stage serialize), writes <fif_dir>/detections/.

Saves detections only (boxes + labels + raw reply), not crops: crops can be cut from the boxes at
any time, so changing the crop rules never needs another model run.

Output (append-only, resumable; finished images are skipped on rerun):
    <out-dir>/detections.jsonl   one record per image:
        {"id": [entity, cid], "image_path", "size": [w, h], "model", "prompt",
         "raw": <model reply>, "detections": [{"class", "bbox_2d": [x1,y1,x2,y2]}, ...],
         "parse_ok": bool, "usage": {...}, "cost_usd": float | null, "seconds", "time"}
    <out-dir>/errors.jsonl       calls that failed after retries (rerun to retry them)

Prompt = LILaC's DETECT_PROMPT (step5_add_subimages.py) + the image size, so boxes are in pixels.

Example:
    python scripts/kg/detect_objects.py --dataset fb15k237 --limit 20
    python scripts/kg/detect_objects.py --dataset fb15k237 --workers 16 --max-cost 15
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.algorithm.fif.data_structure.kg_graph.config import kg_config, kg_datasets  # noqa: E402

DETECT_PROMPT = ("Detect all objects in the image and return ONLY a JSON list "
                 "of {class, bbox_2d:[x1,y1,x2,y2]}. Do NOT include markdown or extra text.")
SIZE_HINT = " The image is {w}x{h} pixels; give bbox_2d in pixel coordinates."


def load_key(env_path: str, name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    with open(env_path) as fh:
        for line in fh:
            k, _, v = line.strip().partition("=")
            if k == name:
                return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} not found in environment or {env_path}")


def parse_detections(text: str):
    """Returns (list, ok). Accepts a bare JSON list, a fenced block, or a list embedded in text."""
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    for candidate in (t, (re.search(r"\[.*\]", t, re.S) or [None])[0]):
        if not candidate:
            continue
        try:
            out = json.loads(candidate)
            if isinstance(out, list):
                return [d for d in out if isinstance(d, dict)], True
        except Exception:
            pass
    return [], False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--out-dir", default=None, help="default: <fif_dir>/detections")
    ap.add_argument("--images-json", default=None,
                    help="serialized image shard from embed_kg.py (ids + paths); default: <fif_dir>/serializations/image.json")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--base-url", default="https://llmproxy.uva.nl")
    ap.add_argument("--key-name", default="UvA_API_KEY")
    ap.add_argument("--env-file", default=os.path.join(REPO_ROOT, ".env"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=15.0, help="stop submitting once this run's spend (USD) passes this")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    fif_dir = kg_config(args.dataset)["fif_dir"]
    args.out_dir = args.out_dir or os.path.join(fif_dir, "detections")
    args.images_json = args.images_json or os.path.join(fif_dir, "serializations", "image.json")

    import openai
    from PIL import Image

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "detections.jsonl")
    err_path = os.path.join(args.out_dir, "errors.jsonl")

    with open(args.images_json, encoding="utf-8") as fh:
        items = [(tuple(it["id"]), it["target"]["image_paths"][0]) for it in json.load(fh)]
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(tuple(json.loads(line)["id"]))
                except Exception:
                    pass
    todo = [it for it in items if it[0] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[detect] {len(items)} images, {len(done)} already done, {len(todo)} to do "
          f"(model={args.model}, workers={args.workers}, max_cost=${args.max_cost})", flush=True)
    if not todo:
        return

    client = openai.OpenAI(api_key=load_key(args.env_file, args.key_name), base_url=args.base_url, max_retries=0)
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "cost": 0.0, "tokens": 0, "parse_fail": 0, "budget_left": None}
    stop = threading.Event()

    def one(nid, path):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        prompt = DETECT_PROMPT + SIZE_HINT.format(w=w, h=h)
        last = None
        for attempt in range(args.retries + 1):
            if stop.is_set():
                return None
            try:
                t0 = time.time()
                raw = client.chat.completions.with_raw_response.create(
                    model=args.model,
                    messages=[{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ]}],
                    timeout=180,
                )
                resp = raw.parse()
                text = resp.choices[0].message.content or ""
                dets, ok = parse_detections(text)
                u = resp.usage
                cost = raw.headers.get("x-litellm-response-cost")
                spend, budget = raw.headers.get("x-litellm-key-spend"), raw.headers.get("x-litellm-key-max-budget")
                return {
                    "id": list(nid), "image_path": path, "size": [w, h], "model": resp.model, "prompt": prompt,
                    "raw": text, "detections": dets, "parse_ok": ok,
                    "usage": {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                              "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)},
                    "cost_usd": float(cost) if cost else None,
                    "_budget_left": (float(budget) - float(spend)) if spend and budget else None,
                    "seconds": round(time.time() - t0, 2), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            except Exception as exc:
                last = exc
                status = getattr(exc, "status_code", None)
                if status in (401, 403):        # auth / budget exhausted: no point retrying
                    stop.set()
                    break
                time.sleep(min(60, 2 ** attempt * 3))
        with lock:
            with open(err_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": list(nid), "image_path": path,
                                     "error": f"{type(last).__name__}: {str(last)[:300]}"}) + "\n")
            stats["err"] += 1
        return None

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out_path, "a", encoding="utf-8") as out:
        futures = {}
        it = iter(todo)
        # bounded submission so the cost cap takes effect quickly
        def submit_next():
            if stop.is_set():
                return
            try:
                nid, path = next(it)
            except StopIteration:
                return
            futures[pool.submit(one, nid, path)] = nid
        for _ in range(args.workers * 2):
            submit_next()
        n_done = 0
        while futures:
            for fut in as_completed(list(futures)):
                futures.pop(fut)
                rec = fut.result()
                if rec is not None:
                    left = rec.pop("_budget_left")
                    with lock:
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        stats["ok"] += 1
                        stats["cost"] += rec["cost_usd"] or 0.0
                        stats["tokens"] += rec["usage"]["prompt_tokens"] + rec["usage"]["completion_tokens"]
                        stats["parse_fail"] += 0 if rec["parse_ok"] else 1
                        if left is not None:
                            stats["budget_left"] = left
                    if stats["cost"] > args.max_cost and not stop.is_set():
                        print(f"[detect] cost cap ${args.max_cost} reached, stopping", flush=True)
                        stop.set()
                n_done += 1
                if n_done % 250 == 0:
                    el = time.time() - t_start
                    print(f"[detect] {stats['ok']}/{len(todo)} ok, {stats['err']} errors, "
                          f"{stats['parse_fail']} unparsed, ${stats['cost']:.3f} spent, "
                          f"budget left ${stats['budget_left']}, {el/60:.1f} min", flush=True)
                submit_next()
                break

    el = time.time() - t_start
    print(f"[detect] finished: {stats['ok']} ok, {stats['err']} errors, {stats['parse_fail']} unparsed, "
          f"{stats['tokens']:,} tokens, ${stats['cost']:.3f} spent, budget left ${stats['budget_left']}, "
          f"{el/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
