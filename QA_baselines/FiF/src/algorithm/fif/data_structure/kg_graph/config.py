"""
Per-graph paths, read from config/dataset/<name>/_base.yaml (relative paths resolve against the repo root).

    kg_source       KGSource name (kg_graph/sources)
    data_dir        source triples + images
    fif_dir         detections, summaries, crops, serializations, embeddings
    questions_dir   question sets (jsonl) of this graph only
    questions_file  default question set (a file name inside questions_dir)
    indexer_port    port of this graph's FiF indexer server (also in config/algorithm/fif/retriever_agentic_naive.yaml)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
DATASET_CONFIG_DIR = os.path.join(REPO_ROOT, "config", "dataset")
PATH_KEYS = ("data_dir", "fif_dir", "questions_dir")

# Overrides questions_file for one run (set by scripts/kg/run_fif_kg.py, read by the KG dataset in every worker).
QUESTIONS_FILE_ENV = "KG_QUESTIONS_FILE"


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def kg_datasets() -> List[str]:
    """Dataset names whose config declares a kg_source."""
    out = []
    for name in sorted(os.listdir(DATASET_CONFIG_DIR)):
        path = os.path.join(DATASET_CONFIG_DIR, name, "_base.yaml")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                if (yaml.safe_load(fh) or {}).get("kg_source"):
                    out.append(name)
    return out


def kg_config(dataset: str) -> Dict[str, Any]:
    path = os.path.join(DATASET_CONFIG_DIR, dataset, "_base.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"no config for KG dataset {dataset!r} ({path}); known: {kg_datasets()}")
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not cfg.get("kg_source"):
        raise SystemExit(f"{path} has no kg_source: not a knowledge-graph dataset")
    for key in PATH_KEYS:
        cfg[key] = _abs(cfg[key])
    return cfg


def resolve_questions_file(cfg: Dict[str, Any], questions_file: str = None) -> str:
    """A bare name is looked up in the graph's questions_dir; a path is used as given."""
    name = questions_file or cfg["questions_file"]
    if os.path.isabs(name) or os.sep in name:
        return _abs(name)
    return os.path.join(cfg["questions_dir"], name)
