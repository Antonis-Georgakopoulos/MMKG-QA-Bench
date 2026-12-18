"""KG-guided splitting of filtering answers into list elements.

Some systems return several entities in one string: Query-Driven RAG always answers in free text
("A, B, and C"), and list-returning systems sometimes put a whole list into one element
(["A and B"]). Splitting naively at every "," or "and" breaks entity names that contain them
("Santa Monica, California", "The King and I"). The answer boundaries are therefore decided with
the knowledge graph's own entity dictionary:

  - DB15K: every dbpedia.org/resource name in DB15K_EntityTriples.txt (e.g. Santa_Monica,_California)
  - FB15K-237: every name in FB15K_EntityNames.txt

The dictionary holds exactly these KG entity names, each passed through the shared text
normalisation (normalization.normalize_text); nothing else is added. A string is "recognised" when
its normalised text is in the dictionary. The dictionary only decides where to cut: the elements
are kept exactly as predicted (no alias replacement, no renaming), and the gold answers are never
consulted.

Segmentation of one string:
  1. If it contains ";", it is split at ";" only (the model's explicit list separator).
  2. Otherwise the candidate cut points are ", and", " and " and "," — except a comma between
     digits ("110,436") or anything inside brackets ("(born 1987, London)").
  3. Every cut point is used unless a recognised entity name spans it. Among the segmentations
     that keep multi-piece segments only when they are recognised names, the one covering the most
     characters with recognised names wins; ties go to fewer segments (the longer name).

Free text (Query-Driven RAG) is segmented this way. A structured list element is replaced by its
segments only if the element itself is not a recognised name and every segment is one; otherwise
it is kept whole.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, FrozenSet, List

from normalization import normalize_text

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "source_knowledge_graphs"

_CANDIDATE_SEP = re.compile(r"\s*,\s*and\s+|\s+and\s+|\s*,\s*")
_DBPEDIA_RESOURCE = re.compile(r"<http://dbpedia\.org/resource/([^>]+)>")


@lru_cache(maxsize=None)
def entity_dictionary(dataset: str) -> FrozenSet[str]:
    """Normalised entity names of a dataset's KG (results folder name: DB15K or FB15K_237)."""
    names = set()
    if dataset == "DB15K":
        with open(DATA_DIR / "DB15K" / "DB15K_EntityTriples.txt", encoding="utf-8") as f:
            for line in f:
                names.update(_DBPEDIA_RESOURCE.findall(line))
    elif dataset == "FB15K_237":
        with open(DATA_DIR / "FB15K-237" / "FB15K_EntityNames.txt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 2:
                    names.add(parts[1])
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return frozenset(n for n in (normalize_text(name) for name in names) if n)


def is_recognised(text: str, dictionary: FrozenSet[str]) -> bool:
    return normalize_text(text) in dictionary


def _cut_points(text: str) -> List[re.Match]:
    depth_at = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth:
            depth -= 1
        depth_at.append(depth)
    cuts = []
    for match in _CANDIDATE_SEP.finditer(text):
        start, end = match.start(), match.end()
        if depth_at[start]:
            continue
        if "," in match.group() and match.group().strip() == "," and 0 < start and end < len(text) \
                and text[start - 1].isdigit() and text[end].isdigit():
            continue
        cuts.append(match)
    return cuts


def segment(text: str, dictionary: FrozenSet[str]) -> List[str]:
    """Split one string into answer elements (see module docstring)."""
    text = text.strip()
    if not text:
        return []
    if ";" in text:
        return [part.strip() for part in text.split(";") if part.strip()]

    cuts = _cut_points(text)
    pieces, separators, position = [], [], 0
    for match in cuts:
        pieces.append(text[position:match.start()])
        separators.append(match.group())
        position = match.end()
    pieces.append(text[position:])
    n = len(pieces)

    def span(i: int, j: int) -> str:
        out = pieces[i]
        for k in range(i + 1, j):
            out += separators[k - 1] + pieces[k]
        return out

    # best[i] = (covered characters, -segments, segments) for pieces[i:]
    best = [None] * (n + 1)
    best[n] = (0, 0, [])
    for i in range(n - 1, -1, -1):
        choice = None
        for j in range(i + 1, n + 1):
            candidate = span(i, j)
            recognised = is_recognised(candidate, dictionary)
            if j > i + 1 and not recognised:
                continue  # a cut point is skipped only for a recognised name
            covered, neg_segments, rest = best[j]
            option = (covered + (len(candidate) if recognised else 0), neg_segments - 1, [candidate] + rest)
            if choice is None or option[:2] > choice[:2]:
                choice = option
        best[i] = choice
    return [s.strip() for s in best[0][2] if s.strip()]


def split_free_text(text: str, dataset: str) -> List[str]:
    return segment(text, entity_dictionary(dataset))


def split_list_elements(values: List[Any], dataset: str) -> List[Any]:
    """Expand a structured list: an element is replaced by its segments only when it is not a
    recognised name itself and every segment is recognised."""
    dictionary = entity_dictionary(dataset)
    out: List[Any] = []
    for value in values:
        if isinstance(value, str) and not is_recognised(value, dictionary):
            parts = segment(value, dictionary)
            if len(parts) > 1 and all(is_recognised(p, dictionary) for p in parts):
                out.extend(parts)
                continue
        out.append(value)
    return out
