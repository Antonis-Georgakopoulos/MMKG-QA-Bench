"""
Construction-side path / I/O helpers for the FiF LCG constructor.

FiF-native replacement for lilac's ``src.utils.utils`` that this LCG
construction pipeline was originally written against. It keeps lilac's call
signatures (``input_subpath(config, dataset, alias_key, *parts)`` etc.) so the
ported step files need no call-site changes, but resolves every path through
FiF's own conventions:

  * roots come from ``src.utils.directory`` (DirUtils.mnt_dataset_dir /
    mnt_artifacts_dir); the artifact root is namespaced by the algorithm name,
    matching ``ArtifactManager`` (``<artifacts-mount>/<algo>/<dataset>/...``).
  * ``alias_key -> dirname`` is hardcoded below and aligned with
    ``config/algorithm/fif/artifacts.yaml`` (multimodal_documents,
    image_components_sub, summaries_image, serializations, embeddings, ...).
    Keys with no ArtifactManager counterpart (components, summaries_image_sub,
    temp, htmls, edges, ...) are pipeline-internal extensions.

⚠️ RUNTIME-VALIDATION SEAM: the alias->dirname map and the artifact-root layout
were reconstructed statically from ArtifactManager + artifacts.yaml. They MUST
be validated against a real FiF run — the constructor's outputs must land
exactly where the FiF runtime's ArtifactManager reads them. See the integration
note in how_to_generate_public_code.md.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import src.utils.file_io as IOUtils
import src.utils.directory as DirUtils

# Repo root: .../src/algorithm/fif/lcg_constructor/_construction_utils.py
REPO_ROOT = str(Path(__file__).resolve().parents[4])

# Algorithm namespace under the artifacts mount (matches ArtifactManager).
ALGORITHM_NAME = "fif"

# ── File I/O: reuse FiF's canonical implementations ──────────────────────────
read_json_or_jsonl = IOUtils.read_json_or_jsonl
write_json_file = IOUtils.write_json_file
read_yaml = IOUtils.read_yaml

# ── alias_key -> dirname (aligned with config/algorithm/fif/artifacts.yaml) ──
# Inputs live under datasets/<DS>/ ; artifacts under <artifacts-mount>/<algo>/<DS>/ .
# NOTE: dirnames are *bare* (no trailing "/dev"); callers append the split.
_INPUT_ALIAS = {
    "image_components_dirname": "image_components",
    "parsed_documents_dirname": "multimodal_documents",  # read-side seed fallback
    "pdf_pages_dirname":        "pdf_pages",
    "htmls_dirname":            "htmls",
}
_ARTIFACT_ALIAS = {
    # keys with an ArtifactManager / artifacts.yaml counterpart
    "parsed_documents_dirname":         "multimodal_documents",  # artifacts.yaml: multimodal_documents
    "subimage_components_dirname":      "image_components_sub",   # artifacts.yaml: image_components_sub
    "image_summaries_dirname":          "summaries_image",        # artifacts.yaml: summaries_image
    "embedding_serializations_dirname": "serializations",         # artifacts.yaml: serializations
    "embeddings_dirname":               "embeddings",             # artifacts.yaml: embeddings
    "query_decomposition_dirname":      "query_decomposition",    # artifacts.yaml: query_decomposition
    # pipeline-internal extensions (no ArtifactManager counterpart)
    "component_dirname":                "components",
    "image_subsummaries_dirname":       "summaries_image_sub",
    "edges_dirname":                    "edges",
    "image_docs_dirname":               "resized_images",
    "dla_results_dirname":              "dla_results",
    "htmls_dirname":                    "htmls",
    "temp_dirname":                     "temp",
}


def _algorithm_name(config) -> str:
    if isinstance(config, dict):
        return config.get("algorithm_name", ALGORITHM_NAME)
    return ALGORITHM_NAME


def dataset_root(config, dataset_name: str) -> str:
    """``<datasets-mount>/<DS>`` — immutable, user-provided inputs."""
    return os.path.join(DirUtils.mnt_dataset_dir(), dataset_name)


def artifact_root(config, dataset_name: str) -> str:
    """``<artifacts-mount>/<algo>/<DS>`` — pipeline outputs (matches ArtifactManager)."""
    return os.path.join(DirUtils.mnt_artifacts_dir(), _algorithm_name(config), dataset_name)


def input_subpath(config, dataset_name: str, alias_key: str, *parts: str) -> str:
    """Resolve an input dir under ``datasets/<DS>/``; extra parts (e.g. "dev") are appended."""
    base = os.path.join(dataset_root(config, dataset_name), _INPUT_ALIAS[alias_key])
    return os.path.join(base, *parts) if parts else base


def artifact_subpath(config, dataset_name: str, alias_key: str, *parts: str) -> str:
    """Resolve an artifact dir under ``<artifacts-mount>/<algo>/<DS>/``; extra parts appended."""
    base = os.path.join(artifact_root(config, dataset_name), _ARTIFACT_ALIAS[alias_key])
    return os.path.join(base, *parts) if parts else base


def _is_populated_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    return any(not e.startswith(".") for e in os.listdir(path))


def parsed_documents_path(config, dataset_name: str, split: str = "dev") -> str:
    """Read-side parsed_documents: artifact copy if populated, else the dataset seed."""
    artifact_p = artifact_subpath(config, dataset_name, "parsed_documents_dirname", split)
    if _is_populated_dir(artifact_p):
        return artifact_p
    return input_subpath(config, dataset_name, "parsed_documents_dirname", split)


def ensure_artifact_parsed_documents(config, dataset_name: str, split: str = "dev") -> str:
    """Initialize ``artifacts/<algo>/<DS>/multimodal_documents/<split>/`` from the seed on first run."""
    src = input_subpath(config, dataset_name, "parsed_documents_dirname", split)
    dst = artifact_subpath(config, dataset_name, "parsed_documents_dirname", split)
    if _is_populated_dir(dst):
        return dst
    if not _is_populated_dir(src):
        raise FileNotFoundError(
            f"Cannot seed parsed_documents: input directory is missing or empty: {src}\n"
            f"For MultimodalQA / MMCoQA, download parsed documents from Hugging Face first (see README)."
        )
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isdir(dst):
        for entry in os.listdir(src):
            s = os.path.join(src, entry)
            d = os.path.join(dst, entry)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
    else:
        shutil.copytree(src, dst)
    print(f"\U0001F4E5  Seeded {dst} ← {src}")
    return dst


def get_component_id(s: str) -> str:
    parts = s.split("_")
    return "_".join(parts[:2])


def index_to_dict(index_dict: list) -> dict:
    reversed_dict = {}
    for key in index_dict:
        if key in reversed_dict:
            raise ValueError(f"Duplicate key found: {key}")
        reversed_dict[index_dict[key]] = int(key)
    return reversed_dict
