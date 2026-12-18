"""
Step 8 orchestrator — config-driven corpus embedding (FiF-native).

Each step8 entry point (``step8_embed_<embedder>.py``) calls :func:`run_embedder`
with a key from FiF's ``EMBEDDER_REGISTRY`` (e.g. ``"mmembed"``). ``run_embedder``:

1. Reads ``config/lcg_constructor/embedding_params.yaml`` for the selected
   embedder's matrix of (dataset_type × component) → (max_length, batch_size).
2. Optionally filters by CLI flags (``--benchmarks`` / ``--components``).
3. Builds the embedder via ``EMBEDDER_REGISTRY`` (mirrors the indexer client's
   ``_build_embedder_from_config``) and, for each (dataset, component) pair,
   calls ``embedder.encode_file_offline`` on the step-7 serialization file,
   writing ``<embeddings>/<embedder>/<component>.pt`` (+ ``.json`` index).

This replaces lilac's sharded ``encode_one_corpus`` with FiF's
``BaseEmbedder.encode_file_offline`` path.

⚠️ RUNTIME-VALIDATION SEAM (highest-risk layer of the port):
   * Only embedders registered in ``src.model.embedder.registry.EMBEDDER_REGISTRY``
     (currently ``mmembed``, ``nvembed_v2``) work. lilac's ``mme5`` / ``unime``
     are NOT registered — their step8 files will raise a clear error until the
     embedder is added to the registry + ``embedding_params.yaml``.
   * batch_size / num_gpus from lilac do not map onto FiF's server-based
     ``encode_file_offline`` (batching is handled inside the embedder); only
     ``max_length`` is forwarded via ``EncodingParameters``.
   * The serialization→embedding file naming and the OfflineEncodingInput
     contract were reconstructed statically; validate against a real run.
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Optional, Tuple

import src.utils.directory as DirUtils
from src.model.embedder.registry import EMBEDDER_REGISTRY
from src.model.mllm.utils.constants import LoadMode
from src.model.embedder.data_structure.input import (
    EncodingParameters,
    OfflineEncodingInput,
)
from src.algorithm.fif.lcg_constructor._construction_utils import (
    read_yaml, REPO_ROOT, artifact_subpath,
)


METADATA_CONFIG_PATH = f"{REPO_ROOT}/config/lcg_constructor/a.yaml"
PARAMS_CONFIG_PATH   = f"{REPO_ROOT}/config/lcg_constructor/embedding_params.yaml"


def _parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("-b", "--benchmarks", default="",
                   help="Space-separated subset of benchmarks. Default: all registered.")
    p.add_argument("-c", "--components", default="",
                   help="Space-separated subset of components. Default: every component "
                        "defined for the embedder + dataset-type in embedding_params.yaml.")
    p.add_argument("--embedder_gpu", type=int, default=None,
                   help="CUDA device index for local-mode embedders (omit for remote/server mode).")
    return p.parse_args()


def _resolve_component_spec(spec: Any) -> Tuple[str, str]:
    """Normalize a YAML component entry into ``(input_name, output_name)``."""
    if isinstance(spec, str):
        return spec, spec
    if isinstance(spec, dict) and "in" in spec and "out" in spec:
        return spec["in"], spec["out"]
    raise ValueError(f"Unrecognized component spec: {spec!r}")


def _lookup_params(
    embedder_cfg: Dict[str, Any],
    dataset_name: str,
    dataset_type: str,
    in_name: str,
) -> Optional[Dict[str, Any]]:
    """Per-dataset override → per-type default. Returns None if unmapped."""
    per_ds = embedder_cfg.get("per_dataset", {}).get(dataset_name, {})
    if in_name in per_ds:
        return per_ds[in_name]
    return embedder_cfg.get("params_by_type", {}).get(dataset_type, {}).get(in_name)


def _register_embedder(factory, name: str) -> None:
    """Register local/remote implementations for a known FiF embedder.

    Mirrors ``src/algorithm/fif/data_structure/indexer/client.py``.
    """
    if name == "mmembed":
        from src.model.embedder.embedders.mmembed.local import MMEmbedLocal
        from src.model.embedder.embedders.mmembed.client import MMEmbedClient
        factory.register(LoadMode.LOCAL, MMEmbedLocal)
        factory.register(LoadMode.REMOTE, MMEmbedClient)
    elif name == "nvembed_v2":
        from src.model.embedder.embedders.nvembed_v2.local import NVEmbedV2Local
        from src.model.embedder.embedders.nvembed_v2.client import NVEmbedV2Client
        factory.register(LoadMode.LOCAL, NVEmbedV2Local)
        factory.register(LoadMode.REMOTE, NVEmbedV2Client)
    elif name == "jinaclipv2":
        from src.model.embedder.embedders.jinaclipv2.local import JinaClipV2Local
        factory.register(LoadMode.LOCAL, JinaClipV2Local)
    else:
        raise ValueError(
            f"Embedder {name!r} is not wired into FiF. Supported: mmembed, nvembed_v2. "
            f"To add it: register it in src.model.embedder.registry.EMBEDDER_REGISTRY and here."
        )


def _build_embedder(embedder_name: str, embedder_gpu: Optional[int] = None):
    """Construct + initiate a FiF embedder by registry name (mirrors indexer client)."""
    if embedder_name not in EMBEDDER_REGISTRY:
        raise ValueError(
            f"Embedder {embedder_name!r} not in EMBEDDER_REGISTRY "
            f"(available: {list(EMBEDDER_REGISTRY.keys())})."
        )
    embed_cfg_path = os.path.join(DirUtils.embedder_config_dir(), embedder_name, "_base.yaml")
    embed_cfg = read_yaml(embed_cfg_path) if os.path.exists(embed_cfg_path) else {}
    load_mode = LoadMode(embed_cfg.get("load_mode", "local"))

    factory = EMBEDDER_REGISTRY[embedder_name]()
    _register_embedder(factory, embedder_name)

    kwargs: Dict[str, Any] = {}
    if embedder_gpu is not None:
        kwargs["cuda_num"] = embedder_gpu

    embedder = factory.create(mode=load_mode, **kwargs)
    embedder.initiate()
    return embedder


def run_embedder(embedder_name: str, *, embedder_gpu: Optional[int] = None) -> None:
    """Drive a FiF embedder across the (dataset × component) matrix declared for
    ``embedder_name`` in ``embedding_params.yaml``.

    ``embedder_name`` must be a key in ``EMBEDDER_REGISTRY`` (e.g. ``"mmembed"``).
    """
    args = _parse_cli()
    if embedder_gpu is None:
        embedder_gpu = args.embedder_gpu

    meta   = read_yaml(METADATA_CONFIG_PATH)
    params = read_yaml(PARAMS_CONFIG_PATH)

    embedder_cfg = params.get("embedders", {}).get(embedder_name)
    if embedder_cfg is None:
        raise KeyError(
            f"Embedder {embedder_name!r} not found in {PARAMS_CONFIG_PATH}. "
            f"Available: {list(params.get('embedders', {}).keys())}"
        )

    all_benchmarks = list(meta["dataset_metadata"].keys())
    selected_bench = [b for b in (args.benchmarks.split() or all_benchmarks) if b in all_benchmarks]
    if args.benchmarks:
        missing = set(args.benchmarks.split()) - set(all_benchmarks)
        if missing:
            print(f"⚠️  Unknown benchmarks ignored: {sorted(missing)}")
    component_filter = set(args.components.split())   # empty = all

    embedder = _build_embedder(embedder_name, embedder_gpu)

    try:
        for ds in selected_bench:
            ds_meta = meta["dataset_metadata"][ds]
            ds_type = ds_meta["type"]
            component_specs = embedder_cfg.get("components_by_type", {}).get(ds_type)
            if not component_specs:
                print(f"⚠️  {ds}: no components defined for type={ds_type} on {embedder_name} — skip")
                continue

            for spec in component_specs:
                in_name, out_name = _resolve_component_spec(spec)
                if component_filter and out_name not in component_filter:
                    continue

                p = _lookup_params(embedder_cfg, ds, ds_type, in_name)
                if p is None:
                    print(f"⚠️  {ds}/{in_name}: no params in YAML — skip")
                    continue

                corpus_in = artifact_subpath(
                    meta, ds, "embedding_serializations_dirname", f"{in_name}.json"
                )
                if not os.path.exists(corpus_in):
                    print(f"    skip (no input): {corpus_in}")
                    continue

                out_dir = artifact_subpath(meta, ds, "embeddings_dirname", embedder_name)
                os.makedirs(out_dir, exist_ok=True)
                out_pt   = os.path.join(out_dir, f"{out_name}.pt")
                out_json = os.path.join(out_dir, f"{out_name}.json")

                print(f"==> {embedder_name} {ds}:{out_name}  max_length={p.get('max_length')}")

                enc_params = EncodingParameters(max_length=int(p["max_length"]))
                embedder.encode_file_offline(
                    OfflineEncodingInput(
                        in_filepath=corpus_in,
                        out_embeddings_path=out_pt,
                        out_index_path=out_json,
                    ),
                    enc_params,
                )
    finally:
        free = getattr(embedder, "free", None)
        if callable(free):
            free()
