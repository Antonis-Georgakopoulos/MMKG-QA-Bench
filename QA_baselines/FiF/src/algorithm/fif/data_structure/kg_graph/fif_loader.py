"""
Graph loading for FiF's retriever and indexer server when the target dataset is a knowledge graph.

FiF builds a LayeredComponentGraph from documents and caches it as <artifacts>/cache/graph.pickle.
For a knowledge graph (DB15K, FB15K-237, ...) the graph comes from KGGraph.from_source instead,
with the KGSource named by the dataset config (kg_source). It is cached the same way, under its own
name so it can never be mixed up with a document graph. The cache folder is per dataset
(<artifacts>/fif/<dataset name>/cache), so graphs never share a cache.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import src.utils.file_io as IOUtils

from .graph import KGGraph
from .sources import get_source

KG_GRAPH_CACHE = "kg_graph.pickle"


def is_kg_dataset(dataset) -> bool:
    return hasattr(dataset, "kg_data_dir") and hasattr(dataset, "kg_fif_dir") and hasattr(dataset, "kg_source")


def load_kg_graph(dataset, cache_dir: str, log=print) -> KGGraph:
    path = os.path.join(cache_dir, KG_GRAPH_CACHE)
    if os.path.exists(path):
        log(f"[KGGraph] Loading graph from {path} ...")
        try:
            graph = IOUtils.load_pickle(path)
            cached = getattr(graph, "source_name", None)
            if cached == dataset.kg_source:
                return graph
            log(f"[KGGraph] Cached graph is from source {cached!r}, expected {dataset.kg_source!r}; rebuilding.")
        except Exception as exc:
            log(f"[KGGraph] Failed to load cached graph ({exc}); rebuilding.")
    log(f"[KGGraph] Building graph from {dataset.kg_data_dir} (artifacts: {dataset.kg_fif_dir}) ...")
    graph = KGGraph.from_source(get_source(dataset.kg_source), dataset.kg_data_dir,
                                fif_dir=dataset.kg_fif_dir, verbose=True)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 100_000))
        IOUtils.save_pickle(graph, path)
        sys.setrecursionlimit(old)
        log(f"[KGGraph] Graph saved to {path}")
    except Exception as exc:
        log(f"[KGGraph] Failed to save graph cache ({exc}); continuing without cache.")
        try:
            os.remove(path)
        except OSError:
            pass
    return graph
