"""
FB15K-237 (Freebase): entities are MIDs ('/m/0_z91'), names come from FB15K_EntityNames.txt.

    docname    '/m/0_z91'                                   (the MID, unique)
    title      'Brownsville, Texas'                         (name exactly as in FB15K_EntityNames.txt)
    relation   '/location/us_county/county_seat'            (full Freebase path, as in the file and the questions)
    attribute  'people.person.date_of_birth'                (full path without http://rdf.freebase.com/ns/)

Names are not made unique: 15 names are shared by two or three MIDs (e.g. 'Luxembourg'), and the
question sets use the plain names as gold answers. The MID keeps the entities apart.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..components import EntityTriple, LiteralTriple
from .base import KGSource, strip_angle

FREEBASE_NS = "http://rdf.freebase.com/ns/"


class FB15K237Source(KGSource):

    name = "fb15k237"
    entity_triples_file  = "FB15K_EntityTriples.txt"
    literal_triples_file = "FB15K_NumericalTriples.txt"
    image_index_file     = "FB15K_ImageIndex.txt"
    names_file           = "FB15K_EntityNames.txt"

    def load(self, data_dir: str) -> "FB15K237Source":
        super().load(data_dir)
        self._names: Dict[str, str] = {}
        path = self.path(self.names_file)
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    raise ValueError(f"{path}:{lineno}: cannot parse entity name line: {line!r}")
                self._names[parts[0].strip()] = parts[1].strip()
        return self

    def entity_name(self, token: str) -> str:
        mid = strip_angle(token)
        if not mid.startswith("/m/"):
            raise ValueError(f"Unexpected Freebase MID: {token}")
        return mid

    def entity_title(self, docname: str) -> str:
        return self._names.get(docname, docname)     # every MID has a name in the shipped file

    def question_entity(self, token: str) -> Optional[str]:
        return token if isinstance(token, str) and token.startswith("/m/") else None

    def parse_entity_triples(self, path: str) -> List[EntityTriple]:
        """'/m/h /rel/path /m/t .' per line."""
        triples: List[EntityTriple] = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ")
                if len(parts) != 4 or parts[3] != ".":
                    raise ValueError(f"{path}:{lineno}: cannot parse entity triple: {line!r}")
                triples.append(EntityTriple(
                    head         = self.entity_name(parts[0]),
                    relation     = parts[1],
                    relation_uri = parts[1],
                    tail         = self.entity_name(parts[2]),
                ))
        return triples

    def parse_literal_triples(self, path: str) -> List[LiteralTriple]:
        """'/m/h\\t<http://rdf.freebase.com/ns/a.b.c>\\tvalue' per line (no datatype)."""
        triples: List[LiteralTriple] = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) != 3:
                    raise ValueError(f"{path}:{lineno}: cannot parse literal triple: {line!r}")
                rel_uri = strip_angle(parts[1])
                label = rel_uri[len(FREEBASE_NS):] if rel_uri.startswith(FREEBASE_NS) else rel_uri
                triples.append(LiteralTriple(
                    head         = self.entity_name(parts[0]),
                    relation     = label,
                    relation_uri = rel_uri,
                    value        = parts[2].strip(),
                    datatype     = None,
                ))
        return triples
