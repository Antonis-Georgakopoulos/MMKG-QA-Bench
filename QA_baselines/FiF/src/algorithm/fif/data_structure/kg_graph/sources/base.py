"""
KGSource: everything that differs between knowledge graphs (file names, id formats, names, relation labels).

KGGraph.from_source() is generic: it only sees the parsed triples, the image index and the titles a
source hands it. To add a graph, write one KGSource subclass (see db15k.py, fb15k237.py), register it
in sources/__init__.py, and add config/dataset/<name>/_base.yaml with `kg_source: <name>`.

Every graph keeps its own files (see config/dataset/<name>/_base.yaml):
    data_dir        source triples + images                     (data/<GRAPH>)
    fif_dir         detections, summaries, crops, embeddings     (data/<GRAPH>_fif)
    questions_dir   question sets                                (questions/<name>)
    FiF artifacts   graph cache + embeddings for the server      (<OMDR_MOUNT>/algorithm_artifacts/fif/<name>)
"""

from __future__ import annotations

import os
import re
from typing import List, Optional, Tuple

from ..components import EntityTriple, LiteralTriple


class KGSource:

    name: str = ""

    # file names inside data_dir
    entity_triples_file: str = ""
    literal_triples_file: str = ""
    image_index_file: str = ""
    images_dir: str = "images"

    # ------------------------------------------------------------ setup

    def load(self, data_dir: str) -> "KGSource":
        """Read whatever the source needs besides the triples (e.g. an entity-name table). Returns self."""
        self.data_dir = data_dir
        return self

    def path(self, filename: str) -> str:
        return os.path.join(self.data_dir, filename)

    # ------------------------------------------------------------ per-graph rules

    def parse_entity_triples(self, path: str) -> List[EntityTriple]:
        raise NotImplementedError

    def parse_literal_triples(self, path: str) -> List[LiteralTriple]:
        raise NotImplementedError

    def parse_image_index(self, path: str) -> List[Tuple[str, str]]:
        """(entity docname, image folder) pairs in file order. Default: '<entity token>\\t<folder>'."""
        pairs: List[Tuple[str, str]] = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    raise ValueError(f"{path}:{lineno}: cannot parse image index line: {line!r}")
                pairs.append((self.entity_name(parts[0]), parts[1].strip()))
        return pairs

    def entity_name(self, token: str) -> str:
        """Entity token as it appears in the source files -> docname."""
        raise NotImplementedError

    def entity_title(self, docname: str) -> str:
        """Human-readable name shown to the embedder and the LLM."""
        raise NotImplementedError

    def question_entity(self, token: str) -> Optional[str]:
        """Entity reference in a question file (supporting_subgraph subjects/objects) -> docname, else None."""
        raise NotImplementedError


# ---------------------------------------------------------------- shared helpers

def strip_angle(token: str) -> str:
    token = token.strip()
    if token.startswith("<") and token.endswith(">"):
        token = token[1:-1]
    return token


def natural_key(filename: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", filename)]
