"""
KGGraph: a knowledge graph (DB15K, FB15K-237, ...) exposed through the same interface FiF's agents
and indexers use on LayeredComponentGraph.

    entity            -> "document" (Layer 0 root node)
    facts / images    -> components (Layer 1)
    single triples    -> subcomponents (Layer 2)
    image crops       -> Layer 2 children of each image (LILaC step 5, from fif_dir)
    entity triples    -> cross-entity edges, outgoing only (head -> tail), as in the source data

Everything graph-specific (file names, id format, names, relation labels) lives in a KGSource
(kg_graph/sources); this module is the same for every graph.

Faithfulness rules (by design):
    - no inverse relations, no inferred facts
    - every line of the source files is kept: duplicates, self-loops, rdf:type, seeAlso
    - images are used as they are on disk; missing image folders are skipped (and counted)

Edge construction mirrors LayeredComponentGraph._generate_inter_document_edges:
    head root            -> tail root
    head relation table  -> every Layer 1 component of the tail entity
    head triple row      -> nothing (Layer 2 nodes carry no cross-document edges in FiF either)
"""

from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID

from .crops import load_crops, load_crop_summaries, load_image_summaries
from .components import (
    EntityImage, EntityProfile, EntitySubImage, EntityTriple, KGComponent, LiteralFact,
    LiteralTriple, RelationTable, TripleRow,
)
from .sources import KGSource
from .sources.base import natural_key


ROOT_CID = "root"

# ============================================================ one entity = one document

class EntityDocument:
    """Mirrors the DocumentTree accessors FiF uses."""

    def __init__(self, docname: str, title: str) -> None:
        self._docname = docname
        self._title = title
        self._root_node = Node(nid=(docname, ROOT_CID))
        self._cid_to_node: Dict[str, Node] = {}
        self._modality_to_nodes: Dict[str, List[Node]] = defaultdict(list)

    # ---- construction
    def _add(self, component: KGComponent, parent: Node, modality: str) -> Node:
        node = Node(nid=(self._docname, component.get_id()))
        node.set_component(component)
        parent.add_child_node(node)              # also sets node's parent
        self._cid_to_node[component.get_id()] = node
        self._modality_to_nodes[modality].append(node)
        return node

    # ---- DocumentTree-compatible API
    def get_filename(self) -> str:
        return self._docname

    def get_title(self) -> str:
        return self._title

    def get_root_node(self) -> Node:
        return self._root_node

    @property
    def root_node(self) -> Node:
        return self._root_node

    def get_component_list(self) -> List[Node]:
        return list(self._cid_to_node.values())

    def get_global_component_ids_list(self) -> List[Type_NID]:
        return [(self._docname, cid) for cid in self._cid_to_node]

    def get_component_nids(self) -> List[Type_NID]:
        """Layer 1 only (exactly one '_' in the cid), like DocumentTree."""
        return [(self._docname, cid) for cid in self._cid_to_node if cid.count("_") == 1]

    def get_component_by_cid(self, cid: str) -> Optional[Node]:
        if cid == ROOT_CID:
            return self._root_node
        return self._cid_to_node.get(cid)

    def get_components_by_modality(self, modality) -> List[Node]:
        key = getattr(modality, "value", modality)
        return list(self._modality_to_nodes.get(key, []))

    def get_cid_to_component(self) -> Dict[str, Node]:
        return self._cid_to_node

    def get_component_statistics(self) -> Dict[str, int]:
        return {m: len(nodes) for m, nodes in self._modality_to_nodes.items()}

    def set_node_resolver(self, resolver) -> None:
        self._root_node.set_resolver(resolver)
        for node in self._cid_to_node.values():
            node.set_resolver(resolver)


# ============================================================ the graph

class KGGraph:

    def __init__(self) -> None:
        # Same attribute names as LayeredComponentGraph (TreeIndexer's self-test reads _docname_to_rootnode).
        self._docname_to_document: Dict[str, EntityDocument] = {}
        self._docname_to_rootnode: Dict[str, Node] = {}
        self._stats: Dict[str, object] = {}
        self.source_name: str = ""          # KGSource name, e.g. "db15k"

    # ------------------------------------------------------------ build

    @classmethod
    def from_source(cls, source: KGSource, data_dir: str, fif_dir: Optional[str] = None,
                    verbose: bool = True) -> "KGGraph":
        """
        source:   the graph's KGSource (kg_graph/sources), e.g. get_source("fb15k237").
        data_dir: the graph's folder (triples, image index, images/).
        fif_dir:  optional folder with the LILaC-style image artifacts (see kg_graph/crops.py):
                  whole-image summaries (step 0), object crops and their summaries (step 5).
                  Without it, images have no summary and no crops.
        """
        t0 = time.time()
        graph = cls()
        graph.source_name = source.name
        source.load(data_dir)
        title = source.entity_title

        crops_by_image: Dict[Tuple[str, str], List[dict]] = {}
        image_summaries: Dict[Tuple[str, str], str] = {}
        crop_summaries: Dict[Tuple[str, str, int], str] = {}
        if fif_dir:
            fif_dir = os.path.abspath(fif_dir)
            crops_by_image  = load_crops(fif_dir)
            image_summaries = load_image_summaries(fif_dir)
            crop_summaries  = load_crop_summaries(fif_dir)
        n_crops = n_crop_summaries = 0

        entity_triples  = source.parse_entity_triples(source.path(source.entity_triples_file))
        literal_triples = source.parse_literal_triples(source.path(source.literal_triples_file))
        image_pairs     = source.parse_image_index(source.path(source.image_index_file))
        images_root     = source.path(source.images_dir)

        # Entities: everything that appears anywhere, in first-seen order.
        entities: Dict[str, None] = {}
        for t in entity_triples:
            entities.setdefault(t.head); entities.setdefault(t.tail)
        for t in literal_triples:
            entities.setdefault(t.head)
        for name, _ in image_pairs:
            entities.setdefault(name)

        literals_by_head: Dict[str, List[LiteralTriple]] = defaultdict(list)
        for t in literal_triples:
            literals_by_head[t.head].append(t)

        # head -> relation_uri -> triples (relations in first-seen order, triples in file order)
        relations_by_head: Dict[str, Dict[str, List[EntityTriple]]] = defaultdict(dict)
        for t in entity_triples:
            relations_by_head[t.head].setdefault(t.relation_uri, []).append(t)

        folders_by_entity: Dict[str, List[str]] = defaultdict(list)
        for name, folder in image_pairs:
            folders_by_entity[name].append(folder)

        missing_folders = 0
        n_images = 0

        for name in entities:
            name_title = title(name)
            doc = EntityDocument(name, name_title)
            root = doc.get_root_node()

            # t_0 profile (+ t_0_<j> one per literal fact)
            literals = literals_by_head.get(name, [])
            profile_node = doc._add(EntityProfile(name, "t_0", name_title, literals), root, "text")
            for j, lit in enumerate(literals):
                doc._add(LiteralFact(name, f"t_0_{j}", name_title, lit), profile_node, "sentence")

            # b_<k> relation tables (+ b_<k>_<j> one per triple)
            for k, (rel_uri, triples) in enumerate(relations_by_head.get(name, {}).items()):
                table = RelationTable(name, f"b_{k}", name_title, triples[0].relation, rel_uri, triples,
                                      [title(t.tail) for t in triples])
                table_node = doc._add(table, root, "table")
                for j, triple in enumerate(triples):
                    doc._add(TripleRow(name, f"b_{k}_{j}", name_title, triple, title(triple.tail)), table_node, "table_segment")

            # i_<k> images, in index order then natural file order
            k = 0
            for folder in folders_by_entity.get(name, []):
                folder_path = os.path.join(images_root, folder)
                if not os.path.isdir(folder_path):
                    missing_folders += 1
                    continue
                files = sorted(
                    (f for f in os.listdir(folder_path) if not f.startswith(".")),
                    key=natural_key,
                )
                for fname in files:
                    img_path = os.path.join(folder_path, fname)
                    img_cid = f"i_{k}"
                    img_summary = image_summaries.get((name, img_cid))
                    img_node = doc._add(EntityImage(name, img_cid, name_title, img_path, folder, summary=img_summary), root, "image")
                    # i_<k>_<n>: LILaC step-5 object crops (Layer 2). Caption = crop summary,
                    # summary = parent image summary, as FiF does for multimodalqa-type data.
                    for crop in crops_by_image.get((name, img_cid), []):
                        if not os.path.isfile(crop["path"]):
                            raise FileNotFoundError(f"crop missing, run scripts/kg/make_crops.py: {crop['path']}")
                        caption = crop_summaries.get((name, img_cid, crop["n"]))
                        doc._add(EntitySubImage(name, f"{img_cid}_{crop['n']}", name_title, crop["path"], folder,
                                                crop["class"], crop["bbox"], crop_caption=caption,
                                                parent_summary=img_summary), img_node, "subimage")
                        n_crops += 1
                        n_crop_summaries += caption is not None
                    k += 1
                    n_images += 1

            graph._docname_to_document[name] = doc
            graph._docname_to_rootnode[name] = root

        for doc in graph._docname_to_document.values():
            doc.set_node_resolver(graph._resolve_node_by_nid)

        graph._add_cross_entity_edges()

        graph._stats = {
            "entities":                 len(graph._docname_to_document),
            "entity_triples":           len(entity_triples),
            "duplicate_entity_triples": sum(c - 1 for c in Counter(entity_triples).values() if c > 1),
            "self_loop_triples":        sum(1 for t in entity_triples if t.head == t.tail),
            "literal_triples":          len(literal_triples),
            "relations":                len({t.relation_uri for t in entity_triples}),
            "literal_attributes":       len({t.relation_uri for t in literal_triples}),
            "image_index_entries":      len(image_pairs),
            "image_folders_missing":    missing_folders,
            "image_components":         n_images,
            "image_summaries":          sum(1 for d in graph._docname_to_document.values()
                                            for n in d.get_components_by_modality("image")
                                            if n.get_component().summary is not None),
            "subimage_components":      n_crops,    # LILaC step-5 object crops
            "crop_summaries":           n_crop_summaries,
            "entities_with_images":     sum(1 for d in graph._docname_to_document.values() if d.get_components_by_modality("image")),
            "build_seconds":            round(time.time() - t0, 2),
        }
        if verbose:
            print(f"[KGGraph] built {source.name} from", data_dir)
            for key, val in graph._stats.items():
                print(f"  {key:<26} {val}")
        return graph

    def _add_cross_entity_edges(self) -> None:
        """head root -> tail root; head relation table -> all Layer 1 nodes of each tail. Outgoing only."""
        for doc in self._docname_to_document.values():
            root = doc.get_root_node()
            for table_node in doc.get_components_by_modality("table"):
                for tail in table_node.get_component().get_hyperlinked_filenames():
                    tail_doc = self._docname_to_document[tail]
                    root.add_outgoing_neighbor(tail_doc.get_root_node())
                    for tail_comp_nid in tail_doc.get_component_nids():
                        table_node.add_outgoing_neighbor(tail_comp_nid)
        for doc in self._docname_to_document.values():
            doc.get_root_node().collapse_neighbors()
            for node in doc.get_component_list():
                node.collapse_neighbors()

    # ------------------------------------------------------------ LayeredComponentGraph-compatible API

    def _resolve_node_by_nid(self, nid: Type_NID) -> Node:
        return self.get_node_by_nid(nid[0], nid[1])

    @staticmethod
    def _strip_json(filename: str) -> str:
        # FiF's generator appends ".json" to every docname (LayeredComponentGraph docnames are file names).
        return filename[:-5] if isinstance(filename, str) and filename.endswith(".json") else filename

    def get_document_by_docname(self, filename: str) -> EntityDocument:
        if filename not in self._docname_to_document:
            filename = self._strip_json(filename)
        if filename not in self._docname_to_document:
            raise ValueError(f"Document with filename {filename} not found.")
        return self._docname_to_document[filename]

    def get_rootnode_by_filename(self, filename: str) -> Node:
        if filename not in self._docname_to_rootnode:
            filename = self._strip_json(filename)
        if filename not in self._docname_to_rootnode:
            raise ValueError(f"Root node for document with filename {filename} not found.")
        return self._docname_to_rootnode[filename]

    def get_node_by_nid(self, docname: str, cid: str) -> Node:
        document = self.get_document_by_docname(docname)
        node = document.get_component_by_cid(cid)
        if node is None:
            raise ValueError(f"Node with ID {cid} not found in document {docname}.")
        return node

    @staticmethod
    def comp_nid_by_subcomp_nid(nid: Type_NID) -> Type_NID:
        return (nid[0], nid[1].rsplit("_", 1)[0])

    @staticmethod
    def get_top_level_modality(nid: Type_NID) -> str:
        return nid[1][0]

    # ------------------------------------------------------------ extras

    def get_docnames(self) -> List[str]:
        return list(self._docname_to_document.keys())

    def iter_components(self, modality: Optional[str] = None) -> Iterable[Node]:
        for doc in self._docname_to_document.values():
            nodes = doc.get_component_list() if modality is None else doc.get_components_by_modality(modality)
            yield from nodes

    def stats(self) -> Dict[str, object]:
        return dict(self._stats)

    def describe_entity(self, docname: str, max_rows: int = 10) -> str:
        """Readable dump of one entity's tree and outgoing edges (debugging)."""
        doc = self.get_document_by_docname(docname)
        root = doc.get_root_node()
        lines = [f"{docname}  [{doc.get_title()}]",
                 f"  root -> {len(root.get_neighbor_nids())} neighbor entities"]
        for node in root.get_children_nodes():
            comp = node.get_component()
            cid = node.get_cid()
            if isinstance(comp, EntityProfile):
                lines.append(f"  {cid:<6} profile: {len(comp.literals)} literal facts")
                for lit in comp.literals[:max_rows]:
                    lines.append(f"           {lit.relation} = {lit.value}" + (f" ({lit.datatype})" if lit.datatype else ""))
            elif isinstance(comp, RelationTable):
                tails = comp.tail_titles
                shown = ", ".join(tails[:max_rows]) + (" ..." if len(tails) > max_rows else "")
                lines.append(f"  {cid:<6} {comp.relation} ({len(tails)} rows, {len(node.get_neighbor_nids())} edges) -> {shown}")
            elif isinstance(comp, EntityImage):
                lines.append(f"  {cid:<6} image {comp.image_folder}/{os.path.basename(comp.image_path)}")
        return "\n".join(lines)
