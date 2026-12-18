"""Registry of knowledge-graph sources. Add a graph: one KGSource subclass + one line here."""

from __future__ import annotations

from typing import Dict, Optional, Type

from .base import KGSource
from .db15k import DB15KSource
from .fb15k237 import FB15K237Source

SOURCE_REGISTRY: Dict[str, Type[KGSource]] = {
    DB15KSource.name:    DB15KSource,
    FB15K237Source.name: FB15K237Source,
}


def get_source(name: str, data_dir: Optional[str] = None) -> KGSource:
    """A fresh source; loaded (names etc.) when data_dir is given."""
    if name not in SOURCE_REGISTRY:
        raise KeyError(f"Unknown KG source {name!r}. Known: {sorted(SOURCE_REGISTRY)}")
    source = SOURCE_REGISTRY[name]()
    return source.load(data_dir) if data_dir else source
