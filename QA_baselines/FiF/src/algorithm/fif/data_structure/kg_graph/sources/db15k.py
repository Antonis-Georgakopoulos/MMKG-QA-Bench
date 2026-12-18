"""
DB15K (DBpedia): entities are http://dbpedia.org/resource/<Name> URIs, relations are URIs.

    docname    'Jackson_County,_Michigan'        (URI without the resource prefix)
    title      'Jackson County, Michigan'        ('_' -> ' ')
    relation   'countySeat'                      (last URI segment; full URI kept in relation_uri)
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..components import EntityTriple, LiteralTriple
from .base import KGSource, strip_angle

ENTITY_PREFIX = "http://dbpedia.org/resource/"

_LITERAL_RE = re.compile(r'^"(?P<value>.*)"(?:\^\^<(?P<dtype>[^>]*)>)?$')


def relation_label(uri: str) -> str:
    """'http://dbpedia.org/ontology/countySeat' -> 'countySeat'; '...rdf-syntax-ns#type' -> 'type'."""
    return re.split(r"[/#]", uri.rstrip("/#"))[-1]


class DB15KSource(KGSource):

    name = "db15k"
    entity_triples_file  = "DB15K_EntityTriples.txt"
    literal_triples_file = "DB15K_NumericalTriples.txt"
    image_index_file     = "DB15K_ImageIndex.txt"

    def entity_name(self, token: str) -> str:
        uri = strip_angle(token)
        if not uri.startswith(ENTITY_PREFIX):
            raise ValueError(f"Unexpected entity URI: {token}")
        return uri[len(ENTITY_PREFIX):]

    def entity_title(self, docname: str) -> str:
        return docname.replace("_", " ")

    def question_entity(self, token: str) -> Optional[str]:
        if isinstance(token, str) and token.startswith(ENTITY_PREFIX):
            return token[len(ENTITY_PREFIX):]
        return None

    def parse_entity_triples(self, path: str) -> List[EntityTriple]:
        """'<h> <r> <t> .' per line."""
        triples: List[EntityTriple] = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ")
                if len(parts) != 4 or parts[3] != ".":
                    raise ValueError(f"{path}:{lineno}: cannot parse entity triple: {line!r}")
                rel_uri = strip_angle(parts[1])
                triples.append(EntityTriple(
                    head         = self.entity_name(parts[0]),
                    relation     = relation_label(rel_uri),
                    relation_uri = rel_uri,
                    tail         = self.entity_name(parts[2]),
                ))
        return triples

    def parse_literal_triples(self, path: str) -> List[LiteralTriple]:
        """
        Two line formats exist in DB15K_NumericalTriples.txt:
            <h> <r> "value"^^<datatype> .        (space separated, the vast majority)
            <h>\\t<r>\\tvalue                       (tab separated, raw dates such as -383-1-1)
        """
        triples: List[LiteralTriple] = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                if "\t" in line:
                    parts = line.split("\t")
                    if len(parts) != 3:
                        raise ValueError(f"{path}:{lineno}: cannot parse tab literal: {line!r}")
                    head, rel, value, dtype = parts[0], parts[1], parts[2].strip(), None
                else:
                    parts = line.strip().split(" ")
                    if len(parts) != 4 or parts[3] != ".":
                        raise ValueError(f"{path}:{lineno}: cannot parse literal triple: {line!r}")
                    head, rel = parts[0], parts[1]
                    m = _LITERAL_RE.match(parts[2])
                    if not m:
                        raise ValueError(f"{path}:{lineno}: cannot parse literal: {parts[2]!r}")
                    value = m.group("value")
                    dtype = relation_label(m.group("dtype")) if m.group("dtype") else None
                rel_uri = strip_angle(rel)
                triples.append(LiteralTriple(
                    head         = self.entity_name(head),
                    relation     = relation_label(rel_uri),
                    relation_uri = rel_uri,
                    value        = value,
                    datatype     = dtype,
                ))
        return triples
