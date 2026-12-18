"""
Component types for a knowledge graph (DB15K, FB15K-237, ...) exposed through FiF's component interface.

Each entity is a "document". Its components (Layer 1) and subcomponents (Layer 2) are:

    t_0          EntityProfile   name + numeric/literal facts of the entity
    t_0_<j>      LiteralFact     one numeric/literal triple            (Layer 2 under t_0)
    b_<k>        RelationTable   all triples (entity, relation_k, *)   (one table per relation)
    b_<k>_<j>    TripleRow       one entity triple                     (Layer 2 under b_<k>)
    i_<k>        EntityImage     one image file from images/<folder>/ (+ its LILaC step-0 summary)
    i_<k>_<n>    EntitySubImage  one detected object crop (LILaC step 5)  (Layer 2 under i_<k>)

Ids follow FiF's convention: Layer 1 cids contain exactly one "_", Layer 2 cids two
(TreeIndexer._infer_level_from_cid), and the first character is the modality letter
(LayeredComponentGraph.get_top_level_modality).

Every component only reflects facts present in the source files; nothing is inferred.
Titles (entity names) are given by the graph's KGSource (kg_graph/sources), never derived here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID
from src.algorithm.fif.utils.constants import EmbeddingMode


@dataclass(frozen=True)
class EntityTriple:
    head: str           # entity docname, e.g. "Jackson_County,_Michigan" (DB15K) or "/m/0msck" (FB15K-237)
    relation: str       # short label, e.g. "countySeat"
    relation_uri: str   # full URI, e.g. "http://dbpedia.org/ontology/countySeat"
    tail: str           # entity docname, e.g. "Jackson,_Michigan"


@dataclass(frozen=True)
class LiteralTriple:
    head: str
    relation: str
    relation_uri: str
    value: str                  # raw lexical value, e.g. "160248" or "-383-1-1"
    datatype: Optional[str]     # e.g. "integer", "double", "date"; None when the line had no ^^type


def _clean(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ")


class KGComponent(Component):
    """Common base: no document hierarchy, nid built from the raw docname (names may contain '/')."""

    def __init__(self, docname: str, cid: str, title: str, images_dir: str = "") -> None:
        super().__init__(
            docname        = docname,
            cid            = cid,
            document_title = title,
            hierarchy_dict = {},
            raw_component  = {},
            images_dir     = images_dir,
        )

    def get_nid(self) -> Type_NID:
        return (self._docpath, self._cid)

    def get_hyperlinked_filenames(self) -> List[str]:
        return []

    def _embedding_obj(self, text: str, images: Optional[List[str]] = None) -> Dict[str, Any]:
        return {
            "id": [self._docpath, self._cid],
            "target": {"text": _clean(text), "images": images or []},
        }


# ---------------------------------------------------------------- text / profile

class EntityProfile(KGComponent):

    def __init__(self, docname: str, cid: str, title: str, literals: List[LiteralTriple]) -> None:
        super().__init__(docname, cid, title)
        self.literals = literals

    def _fact_lines(self) -> List[str]:
        return [f"{lit.relation}: {lit.value}" for lit in self.literals]

    def serialize(self, mode=None) -> Dict[str, Any]:
        text = self._doctitle
        if self.literals:
            text += " [SEP] " + " [SEP] ".join(self._fact_lines())
        return self._embedding_obj(text)

    def serialize_into_prompt(self, next_image_idx: int) -> Tuple[str, List[str], int]:
        prompt = "/*\n[Entity]\n"
        prompt += f"Name: {self._doctitle}\n"
        if self.literals:
            prompt += "Facts:\n" + "".join(f"- {line}\n" for line in self._fact_lines())
        prompt += "*/\n\n"
        return prompt, [], next_image_idx


class LiteralFact(KGComponent):

    def __init__(self, docname: str, cid: str, title: str, literal: LiteralTriple) -> None:
        super().__init__(docname, cid, title)
        self.literal = literal

    def _line(self) -> str:
        return f"{self._doctitle} [SEP] {self.literal.relation} [SEP] {self.literal.value}"

    def serialize(self, mode=None) -> Dict[str, Any]:
        return self._embedding_obj(self._line())

    def serialize_into_prompt(self, next_image_idx: int) -> Tuple[str, List[str], int]:
        prompt = f"/*\n[Fact]\n{self._doctitle} | {self.literal.relation} | {self.literal.value}\n*/\n\n"
        return prompt, [], next_image_idx


# ---------------------------------------------------------------- relations

class RelationTable(KGComponent):
    """All triples of one relation for one head entity. Its tails are the cross-entity edges."""

    def __init__(self, docname: str, cid: str, title: str, relation: str, relation_uri: str,
                 triples: List[EntityTriple], tail_titles: List[str]) -> None:
        super().__init__(docname, cid, title)
        self.relation     = relation
        self.relation_uri = relation_uri
        self.triples      = triples          # file order, duplicates kept
        self.tail_titles  = tail_titles      # one per triple

    @property
    def tails(self) -> List[str]:
        return [t.tail for t in self.triples]

    def get_hyperlinked_filenames(self) -> List[str]:
        return list(dict.fromkeys(self.tails))

    def serialize(self, mode=None) -> Dict[str, Any]:
        tails = " [SEP] ".join(self.tail_titles)
        return self._embedding_obj(f"{self._doctitle} [SEP] {self.relation} [SEP] {tails}")

    def serialize_into_prompt(self, next_image_idx: int) -> Tuple[str, List[str], int]:
        prompt = "/*\n[Relation]\n"
        prompt += f"Entity: {self._doctitle}\n"
        prompt += f"Relation: {self.relation}\n"
        prompt += "subject | relation | object\n"
        prompt += "".join(f"{self._doctitle} | {self.relation} | {t}\n" for t in self.tail_titles)
        prompt += "*/\n\n"
        return prompt, [], next_image_idx


class TripleRow(KGComponent):

    def __init__(self, docname: str, cid: str, title: str, triple: EntityTriple, tail_title: str) -> None:
        super().__init__(docname, cid, title)
        self.triple     = triple
        self.tail_title = tail_title

    def get_hyperlinked_filenames(self) -> List[str]:
        return [self.triple.tail]

    def _line(self) -> str:
        return f"{self._doctitle} [SEP] {self.triple.relation} [SEP] {self.tail_title}"

    def serialize(self, mode=None) -> Dict[str, Any]:
        return self._embedding_obj(self._line())

    def serialize_into_prompt(self, next_image_idx: int) -> Tuple[str, List[str], int]:
        t = self.triple
        prompt = f"/*\n[Triple]\n{self._doctitle} | {t.relation} | {self.tail_title}\n*/\n\n"
        return prompt, [], next_image_idx


# ---------------------------------------------------------------- images

def _lilac_image_text(title: str, section: str, caption: Optional[str], summary: Optional[str], mode) -> str:
    """
    Exact text recipe of FiF's layered_component_graph/component/image.py Image.serialize:

        title + " [SEP] " + section + " [SEP] " + caption_repr [+ " [SEP] " + summary]   (newlines -> spaces)

    caption_repr is " " when there is no caption, else " [SEP] " + caption (FiF's own quirk, kept).
    The summary is appended when "summary" is in mode and a summary exists.
    """
    text = title + " [SEP] " + section
    text += " [SEP] " + (" [SEP] " + caption if caption is not None else " ")
    if (mode is None or EmbeddingMode.SUMMARY.value in mode) and summary is not None:
        text += " [SEP] " + summary
    return text.replace("\n", " ")


class EntityImage(KGComponent):
    """
    One entity image. Mirrors FiF's Image component:
      section  = "" (entities have no page sections)
      caption  = None (KG images have no source caption)
      summary  = LILaC step-0 whole-image summary, if generated
    """

    def __init__(self, docname: str, cid: str, title: str, image_path: str, image_folder: str,
                 summary: Optional[str] = None) -> None:
        super().__init__(docname, cid, title)
        self.image_path   = image_path       # absolute path to the .jpg
        self.image_folder = image_folder     # e.g. "DBIMG00012", "FBIMG00765"
        self.summary      = summary
        self.caption: Optional[str] = None

    def serialize(self, mode=None) -> Dict[str, Any]:
        # FiF step 7 serializes images with mode ["image", "summary"]; None means the same.
        use_image = mode is None or EmbeddingMode.IMAGE.value in mode
        text = _lilac_image_text(self._doctitle, "", self.caption, self.summary, mode)
        return {"id": [self._docpath, self._cid],
                "target": {"text": text, "images": [self.image_path] if use_image else []}}

    def serialize_into_prompt(self, next_image_idx: int) -> Tuple[str, List[str], int]:
        # Same layout as FiF's Image.serialize_into_prompt (the summary is not shown to the LLM there either).
        prompt = "/*\n[Image]\n"
        prompt += "Title: " + self._doctitle + "\n"
        prompt += "Section: " + "" + "\n\n"
        prompt += f"<Image {next_image_idx}>\n"
        if self.caption is not None:
            prompt += "Caption: " + self.caption + "\n"
        prompt += "*/\n\n"
        return prompt, [self.image_path], next_image_idx + 1


class EntitySubImage(EntityImage):
    """
    Layer 2 crop "i_<k>_<n>" of image "i_<k>", from LILaC step 5 (object detection + crop).
    Like FiF's subimages for multimodalqa-type data:
      caption = the crop's own step-5 summary
      summary = the parent image's step-0 summary
      pixels  = the crop
    """

    def __init__(self, docname: str, cid: str, title: str, crop_path: str, image_folder: str,
                 crop_class: str, bbox: List[int],
                 crop_caption: Optional[str] = None, parent_summary: Optional[str] = None) -> None:
        super().__init__(docname, cid, title, crop_path, image_folder, summary=parent_summary)
        self.crop_class = crop_class
        self.bbox       = bbox
        self.caption    = crop_caption
