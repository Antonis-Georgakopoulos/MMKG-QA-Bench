"""
Embed a KGGraph (DB15K, FB15K-237, ...) into the shard files FiF's indexer server loads.

Paths default to the graph's config (config/dataset/<dataset>/_base.yaml): --data-dir = data_dir,
--out-dir and --fif-dir = fif_dir. Every graph writes only into its own fif_dir.

Output layout (point FiF's artifacts `embeddings` dir at <out-dir>/embeddings, i.e.
<OMDR_MOUNT>/algorithm_artifacts/fif/<dataset>/embeddings/<embedder> -> <out-dir>/embeddings/<embedder>):

    <out-dir>/serializations/<shard>.json        embedder input, one item per node
    <out-dir>/embeddings/<embedder>/<shard>.pt   (N x D) tensor
    <out-dir>/embeddings/<embedder>/<shard>.json {"row": [entity, cid]}

Shards, exactly the seven IndexerServer._init_indexers loads:

    level 0  document_title   entity roots          (entity, "root")   text: entity name
    level 1  text             entity profiles       (entity, "t_0")
             table            relation tables       (entity, "b_k")
             image            images                (entity, "i_k")    text (title + step-0 summary) + pixels
    level 2  sentence         literal facts         (entity, "t_0_j")
             table_segment    single triples        (entity, "b_k_j")
             subimage         object crops          (entity, "i_k_n")  text (title + crop summary + image summary) + crop pixels

Stages:
    serialize   graph -> serializations/*.json                       (cheap, runs anywhere)
    embed       serializations -> embeddings via FiF's embedder       (needs the model; GPU)
    verify      row counts, ids, dims, zero rows, full node coverage

Examples:
    python scripts/kg/embed_kg.py --dataset fb15k237 --stage serialize
    python scripts/kg/embed_kg.py --dataset fb15k237 --stage embed                   # jina-clip-v2 (default)
    python scripts/kg/embed_kg.py --dataset db15k --stage embed --embedder mmembed --gpu 0
    python scripts/kg/embed_kg.py --dataset fb15k237 --out-dir /tmp/fb_smoke --stage all --limit 50
    python scripts/kg/embed_kg.py --dataset fb15k237 --out-dir /tmp/fb_dummy --stage all --embedder dummy   # pipeline test, random vectors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.algorithm.fif.data_structure.kg_graph.graph import KGGraph, ROOT_CID  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.config import kg_config, kg_datasets  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.sources import get_source  # noqa: E402


# shard -> (graph modality or None for roots, FiF level)
SHARDS: Dict[str, tuple] = {
    "document_title": (None,            0),
    "text":           ("text",          1),
    "table":          ("table",         1),
    "image":          ("image",         1),
    "sentence":       ("sentence",      2),
    "table_segment":  ("table_segment", 2),
    "subimage":       ("subimage",      2),
}

# max_length (tokens) / batch_size per embedder and shard.
SHARD_PARAMS: Dict[str, Dict[str, Dict[str, int]]] = {
    # jina-clip-v2: 512 is the model's own default text length; images are batched smaller.
    "jinaclipv2": {
        "document_title": {"max_length": 64,  "batch_size": 64},
        "text":           {"max_length": 512, "batch_size": 32},
        "table":          {"max_length": 512, "batch_size": 32},
        "image":          {"max_length": 512, "batch_size": 16},
        "sentence":       {"max_length": 128, "batch_size": 64},
        "table_segment":  {"max_length": 128, "batch_size": 64},
        "subimage":       {"max_length": 512, "batch_size": 16},
    },
    # MM-Embed: FiF's multimodalqa-type values in config/lcg_constructor/embedding_params.yaml
    # (text 1024, sentence 128, table 512, table_segment 256, image 256). document_title has no entry there.
    "mmembed": {
        "document_title": {"max_length": 128,  "batch_size": 64},
        "text":           {"max_length": 1024, "batch_size": 16},
        "table":          {"max_length": 512,  "batch_size": 10},
        "image":          {"max_length": 256,  "batch_size": 8},
        "sentence":       {"max_length": 128,  "batch_size": 64},
        "table_segment":  {"max_length": 256,  "batch_size": 16},
        "subimage":       {"max_length": 256,  "batch_size": 8},
    },
}


# ============================================================ serialize

def _to_embedder_item(obj: dict) -> dict:
    """FiF components emit target.images; the embedder's _parse_file reads target.image_paths."""
    target = obj["target"]
    return {"id": list(obj["id"]), "target": {"text": target["text"], "image_paths": list(target.get("images", []))}}


def build_items(graph: KGGraph, shard: str, limit: Optional[int]) -> List[dict]:
    modality, _ = SHARDS[shard]
    items: List[dict] = []
    if modality is None:
        for name in graph.get_docnames():
            title = graph.get_document_by_docname(name).get_title()
            items.append({"id": [name, ROOT_CID], "target": {"text": title, "image_paths": []}})
            if limit and len(items) >= limit:
                break
        return items
    for node in graph.iter_components(modality):
        items.append(_to_embedder_item(node.get_component().serialize()))
        if limit and len(items) >= limit:
            break
    return items


def stage_serialize(graph: KGGraph, out_dir: str, shards: List[str], limit: Optional[int], overwrite: bool) -> None:
    ser_dir = os.path.join(out_dir, "serializations")
    os.makedirs(ser_dir, exist_ok=True)
    for shard in shards:
        path = os.path.join(ser_dir, f"{shard}.json")
        if os.path.exists(path) and not overwrite:
            print(f"[serialize] {shard:<15} exists, skip ({path})")
            continue
        items = build_items(graph, shard, limit)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(items, fh, ensure_ascii=False)
        n_img = sum(1 for it in items if it["target"]["image_paths"])
        print(f"[serialize] {shard:<15} {len(items):>7} items ({n_img} with images) -> {path}")


# ============================================================ embed

def _load_items(out_dir: str, shard: str) -> List[dict]:
    with open(os.path.join(out_dir, "serializations", f"{shard}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _write_shard(emb_dir: str, shard: str, tensor, ids: List[list]) -> None:
    import torch
    torch.save(tensor, os.path.join(emb_dir, f"{shard}.pt"))
    with open(os.path.join(emb_dir, f"{shard}.json"), "w", encoding="utf-8") as fh:
        json.dump({str(i): list(nid) for i, nid in enumerate(ids)}, fh, ensure_ascii=False)


def stage_embed(out_dir: str, shards: List[str], embedder_name: str, gpu: Optional[int], overwrite: bool) -> None:
    import torch

    emb_dir = os.path.join(out_dir, "embeddings", embedder_name)
    os.makedirs(emb_dir, exist_ok=True)

    todo = [s for s in shards if overwrite or not os.path.exists(os.path.join(emb_dir, f"{s}.pt"))]
    for s in set(shards) - set(todo):
        print(f"[embed] {s:<15} exists, skip")
    if not todo:
        return

    embedder = None
    dim = 64
    if embedder_name != "dummy":
        # Same construction path as FiF's step-8 runner (config/model/embedder/<name>/_base.yaml).
        from src.algorithm.fif.lcg_constructor.embed_runner import _build_embedder
        embedder = _build_embedder(embedder_name, gpu)
        dim = int(embedder.vector_dim)

    try:
        for shard in todo:
            items = _load_items(out_dir, shard)
            ids = [it["id"] for it in items]
            t0 = time.time()

            if not items:
                _write_shard(emb_dir, shard, torch.zeros((0, dim), dtype=torch.float32), [])
                print(f"[embed] {shard:<15} empty shard written (0 x {dim})")
                continue

            if embedder is None:   # dummy: deterministic random unit vectors, for pipeline tests only
                g = torch.Generator().manual_seed(0)
                tensor = torch.nn.functional.normalize(torch.randn((len(items), 64), generator=g), dim=1)
                _write_shard(emb_dir, shard, tensor, ids)
            else:
                from src.model.embedder.data_structure.input import EncodingParameters, OfflineEncodingInput
                p = SHARD_PARAMS.get(embedder_name, SHARD_PARAMS["mmembed"])[shard]
                embedder.encode_file_offline(
                    OfflineEncodingInput(
                        in_filepath         = os.path.join(out_dir, "serializations", f"{shard}.json"),
                        out_embeddings_path = os.path.join(emb_dir, f"{shard}.pt"),
                        out_index_path      = os.path.join(emb_dir, f"{shard}.json"),
                    ),
                    EncodingParameters(max_length=p["max_length"], batch_size=p["batch_size"], show_progress=True),
                )
            print(f"[embed] {shard:<15} {len(items):>7} rows in {time.time() - t0:.1f}s")
    finally:
        free = getattr(embedder, "free", None)
        if callable(free):
            free()


# ============================================================ verify

def stage_verify(graph: Optional[KGGraph], out_dir: str, shards: List[str], embedder_name: str, limit: Optional[int]) -> bool:
    import torch

    emb_dir = os.path.join(out_dir, "embeddings", embedder_name)
    ok = True
    dims = set()
    for shard in shards:
        pt, js = os.path.join(emb_dir, f"{shard}.pt"), os.path.join(emb_dir, f"{shard}.json")
        if not (os.path.exists(pt) and os.path.exists(js)):
            print(f"[verify] {shard:<15} MISSING")
            ok = False
            continue
        tensor = torch.load(pt, map_location="cpu")
        with open(js, encoding="utf-8") as fh:
            index = json.load(fh)
        expected_ids = [it["id"] for it in _load_items(out_dir, shard)]
        problems = []
        if tensor.ndim != 2 or tensor.shape[0] != len(index):
            problems.append(f"shape {tuple(tensor.shape)} vs {len(index)} index rows")
        if [index[str(i)] for i in range(len(index))] != expected_ids:
            problems.append("index ids differ from serialization order")
        if graph is not None and not limit:
            modality, _ = SHARDS[shard]
            n_nodes = len(graph.get_docnames()) if modality is None else sum(1 for _ in graph.iter_components(modality))
            if n_nodes != len(index):
                problems.append(f"{len(index)} rows but graph has {n_nodes} nodes")
        n_zero = int((tensor.abs().sum(dim=1) == 0).sum()) if tensor.numel() else 0
        if n_zero:
            problems.append(f"{n_zero} all-zero rows (embedder errors are replaced by zeros)")
        if tensor.shape[0]:
            dims.add(int(tensor.shape[1]))
        status = "ok" if not problems else "PROBLEM: " + "; ".join(problems)
        print(f"[verify] {shard:<15} {tuple(tensor.shape)}  {status}")
        ok &= not problems
    if len(dims) > 1:
        print(f"[verify] PROBLEM: shards have different dims {dims}; TreeIndexer requires one D")
        ok = False
    print("[verify] all shards ok" if ok else "[verify] problems found")
    return ok


# ============================================================ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--data-dir", default=None, help="default: data_dir of the dataset config")
    ap.add_argument("--out-dir", default=None, help="default: fif_dir of the dataset config")
    ap.add_argument("--fif-dir", default=None,
                    help="LILaC-style image artifacts (summaries, crops); default: fif_dir of the dataset config")
    ap.add_argument("--stage", choices=["serialize", "embed", "verify", "all"], default="all")
    ap.add_argument("--shards", nargs="*", default=list(SHARDS), choices=list(SHARDS))
    ap.add_argument("--embedder", default="jinaclipv2",
                    help="FiF EMBEDDER_REGISTRY key (jinaclipv2, mmembed) or 'dummy' for a pipeline test")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index for the local embedder")
    ap.add_argument("--limit", type=int, default=None, help="only the first N items per shard (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = kg_config(args.dataset)
    args.data_dir = args.data_dir or cfg["data_dir"]
    args.out_dir = args.out_dir or cfg["fif_dir"]
    args.fif_dir = args.fif_dir or cfg["fif_dir"]
    print(f"[{args.dataset}] data {args.data_dir} | artifacts {args.fif_dir} | out {args.out_dir}")

    graph = None
    if args.stage in ("serialize", "all") or (args.stage == "verify" and not args.limit):
        graph = KGGraph.from_source(get_source(cfg["kg_source"]), args.data_dir, fif_dir=args.fif_dir, verbose=False)

    if args.stage in ("serialize", "all"):
        stage_serialize(graph, args.out_dir, args.shards, args.limit, args.overwrite)
    if args.stage in ("embed", "all"):
        stage_embed(args.out_dir, args.shards, args.embedder, args.gpu, args.overwrite)
    if args.stage in ("verify", "all"):
        if not stage_verify(graph, args.out_dir, args.shards, args.embedder, args.limit):
            sys.exit(1)
    if args.stage in ("embed", "all") and args.embedder != "dummy":
        print(f"[next] FiF's server reads <OMDR_MOUNT>/algorithm_artifacts/fif/{args.dataset}/embeddings/{args.embedder}; "
              f"link it: ln -s {os.path.join(args.out_dir, 'embeddings', args.embedder)} "
              f"data/fif_mount/algorithm_artifacts/fif/{args.dataset}/embeddings/{args.embedder}")


if __name__ == "__main__":
    main()
