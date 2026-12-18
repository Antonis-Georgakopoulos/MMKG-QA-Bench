"""
Image and crop summaries for a KG (DB15K, FB15K-237, ...), replicating LILaC's caption steps, via an OpenAI-compatible endpoint.

    --target images  whole-image summaries, LILaC step 0 prompt (image_parser/summarize_images.py)
    --target crops   crop summaries, LILaC step 5 prompt (step5_add_subimages._qwen_caption_crops)

Crops are rebuilt from the saved detections with LILaC's own rules (step5_add_subimages._detect_worker):
boxes parsed with _extract_json_objects, int() coordinates, skip if x2 <= x1 or y2 <= y1, crop with PIL,
numbered from 1 in detection order. Crops are made in memory and sent as PNG, as LILaC saves them.

Output (append-only, resumable; finished items are skipped on rerun):
    <out-dir>/<target>.jsonl   one record per item:
        images: {"id": [entity, "i_k"], ...}
        crops:  {"id": [entity, "i_k", n], "class", "bbox", ...}
        common: "image_path", "model", "prompt", "summary", "finish_reason", "usage", "cost_usd", "seconds", "time"
    <out-dir>/<target>.errors.jsonl

Deviation from LILaC: no max_tokens cap (LILaC: 2048 for images, 512 for crops). gpt-6-luna's hidden
reasoning counts toward the cap, so it could cut replies off; finish_reason is recorded instead.

Example:
    python scripts/kg/summarize_images.py --dataset fb15k237 --target images --max-cost 1 --limit 20
    python scripts/kg/summarize_images.py --dataset fb15k237 --target crops  --workers 64 --max-cost 35

Paths default to the graph's fif_dir (config/dataset/<dataset>/_base.yaml): <fif_dir>/serializations/image.json,
<fif_dir>/detections/detections.jsonl in; <fif_dir>/summaries/ out.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

# LILaC prompts, verbatim
IMAGE_PROMPT = "Generate a summary of the given image. Include all the texts within the image."
CROP_PROMPT = ("Generate a summary of the given image region. "
               "Include all the texts within it.")


def load_key(env_path: str, name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    with open(env_path) as fh:
        for line in fh:
            k, _, v = line.strip().partition("=")
            if k == name:
                return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} not found in environment or {env_path}")


from src.algorithm.fif.data_structure.kg_graph.crops import lilac_crop_boxes  # noqa: E402  (LILaC crop rules)
from src.algorithm.fif.data_structure.kg_graph.config import kg_config, kg_datasets  # noqa: E402


def build_jobs(target: str, images_json: str, detections_jsonl: str):
    with open(images_json, encoding="utf-8") as fh:
        images = [(tuple(it["id"]), it["target"]["image_paths"][0]) for it in json.load(fh)]
    if target == "images":
        return [{"id": list(nid), "image_path": p} for nid, p in images]
    jobs = []
    with open(detections_jsonl, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for n, cls, box in lilac_crop_boxes(rec["raw"]):
                jobs.append({"id": rec["id"] + [n], "image_path": rec["image_path"], "class": cls, "bbox": box})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["images", "crops"], required=True)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--out-dir", default=None, help="default: <fif_dir>/summaries")
    ap.add_argument("--images-json", default=None, help="default: <fif_dir>/serializations/image.json")
    ap.add_argument("--detections", default=None, help="default: <fif_dir>/detections/detections.jsonl")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--base-url", default="https://llmproxy.uva.nl")
    ap.add_argument("--key-name", default="UvA_API_KEY")
    ap.add_argument("--env-file", default=os.path.join(REPO_ROOT, ".env"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--max-cost", type=float, required=True, help="stop once this run's spend (USD) passes this")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    fif_dir = kg_config(args.dataset)["fif_dir"]
    args.out_dir = args.out_dir or os.path.join(fif_dir, "summaries")
    args.images_json = args.images_json or os.path.join(fif_dir, "serializations", "image.json")
    args.detections = args.detections or os.path.join(fif_dir, "detections", "detections.jsonl")

    import openai
    from PIL import Image

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.target}.jsonl")
    err_path = os.path.join(args.out_dir, f"{args.target}.errors.jsonl")
    prompt = IMAGE_PROMPT if args.target == "images" else CROP_PROMPT

    jobs = build_jobs(args.target, args.images_json, args.detections)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(tuple(json.loads(line)["id"]))
                except Exception:
                    pass
    todo = [j for j in jobs if tuple(j["id"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[summarize:{args.target}] {len(jobs)} items, {len(done)} done, {len(todo)} to do "
          f"(model={args.model}, workers={args.workers}, max_cost=${args.max_cost})", flush=True)
    if not todo:
        return

    client = openai.OpenAI(api_key=load_key(args.env_file, args.key_name), base_url=args.base_url, max_retries=0)
    stop = threading.Event()
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "cost": 0.0, "truncated": 0, "budget_left": None}

    def encode(job):
        img = Image.open(job["image_path"]).convert("RGB")
        buf = io.BytesIO()
        if args.target == "crops":
            img.crop(tuple(job["bbox"])).save(buf, format="PNG")      # LILaC saves crops as .png
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        img.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def one(job):
        try:
            url = encode(job)
        except Exception as exc:
            return None, f"image: {type(exc).__name__}: {exc}"
        last = None
        for attempt in range(args.retries + 1):
            if stop.is_set():
                return None, None
            try:
                t0 = time.time()
                raw = client.chat.completions.with_raw_response.create(
                    model=args.model,
                    messages=[{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": url}},
                    ]}],
                    timeout=180,
                )
                resp = raw.parse()
                u = resp.usage
                cost = raw.headers.get("x-litellm-response-cost")
                spend, budget = raw.headers.get("x-litellm-key-spend"), raw.headers.get("x-litellm-key-max-budget")
                rec = dict(job)
                rec.update({
                    "model": resp.model, "prompt": prompt,
                    "summary": resp.choices[0].message.content or "",
                    "finish_reason": resp.choices[0].finish_reason,
                    "usage": {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                              "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)},
                    "cost_usd": float(cost) if cost else None,
                    "_budget_left": (float(budget) - float(spend)) if spend and budget else None,
                    "seconds": round(time.time() - t0, 2), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                return rec, None
            except Exception as exc:
                last = exc
                if getattr(exc, "status_code", None) in (401, 403):
                    stop.set()
                    break
                time.sleep(min(60, 2 ** attempt * 3))
        return None, f"{type(last).__name__}: {str(last)[:300]}"

    t_start = time.time()
    it = iter(todo)
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out_path, "a", encoding="utf-8") as out:
        pending = {}

        def submit_next():
            if stop.is_set():
                return
            job = next(it, None)
            if job is not None:
                pending[pool.submit(one, job)] = job

        for _ in range(args.workers * 2):
            submit_next()
        while pending:
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in finished:
                job = pending.pop(fut)
                rec, err = fut.result()
                with lock:
                    if rec is not None:
                        left = rec.pop("_budget_left")
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        stats["ok"] += 1
                        stats["cost"] += rec["cost_usd"] or 0.0
                        stats["truncated"] += rec["finish_reason"] == "length"
                        if left is not None:
                            stats["budget_left"] = round(left, 2)
                    elif err is not None:
                        with open(err_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps({"id": job["id"], "image_path": job["image_path"], "error": err}) + "\n")
                        stats["err"] += 1
                if stats["cost"] > args.max_cost and not stop.is_set():
                    print(f"[summarize:{args.target}] cost cap ${args.max_cost} reached, stopping", flush=True)
                    stop.set()
                n_done += 1
                if n_done % 500 == 0:
                    print(f"[summarize:{args.target}] {stats['ok']}/{len(todo)} ok, {stats['err']} errors, "
                          f"{stats['truncated']} truncated, ${stats['cost']:.3f} spent, budget left ${stats['budget_left']}, "
                          f"{(time.time() - t_start) / 60:.1f} min", flush=True)
                submit_next()

    print(f"[summarize:{args.target}] finished: {stats['ok']} ok, {stats['err']} errors, {stats['truncated']} truncated, "
          f"${stats['cost']:.3f} spent, budget left ${stats['budget_left']}, {(time.time() - t_start) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
