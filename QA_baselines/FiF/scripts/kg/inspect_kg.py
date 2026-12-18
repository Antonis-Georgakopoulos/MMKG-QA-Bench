"""
Build a KGGraph (DB15K, FB15K-237, ...), print statistics, run consistency checks, and show one entity.

    python scripts/kg/inspect_kg.py --dataset db15k [--entity Jackson_County,_Michigan] [--pickle out.pickle]
    python scripts/kg/inspect_kg.py --dataset fb15k237 [--entity /m/0msck] [--no-fif]

Paths default to the dataset config (data_dir, fif_dir).
"""

import argparse
import os
import pickle
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.algorithm.fif.data_structure.kg_graph.components import RelationTable  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.graph import KGGraph  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.config import kg_config, kg_datasets  # noqa: E402
from src.algorithm.fif.data_structure.kg_graph.sources import KGSource, get_source  # noqa: E402


def check(graph: KGGraph, source: KGSource) -> None:
    """Invariants: every source triple is represented exactly as in the file, ids follow FiF's level rules."""
    triples = source.parse_entity_triples(source.path(source.entity_triples_file))

    # 1. every entity triple (including duplicates) is one row, under the right head + relation table
    rows = 0
    for node in graph.iter_components("table"):
        rows += len(node.get_component().triples)
    assert rows == len(triples), f"rows {rows} != triples {len(triples)}"

    # 2. root edges == distinct (head, tail) pairs; no edge without a source triple (no inverses)
    expected = {(t.head, t.tail) for t in triples}
    actual = set()
    for name in graph.get_docnames():
        for nb in graph.get_rootnode_by_filename(name).get_neighbor_nids():
            actual.add((name, nb[0]))
    assert actual == expected, f"root edges differ: missing {len(expected - actual)}, extra {len(actual - expected)}"

    # 3. cid level rules used by TreeIndexer / DocumentTree
    for name in graph.get_docnames():
        doc = graph.get_document_by_docname(name)
        for node in doc.get_component_list():
            cid = node.get_cid()
            level = 1 if cid.count("_") == 1 else 2
            parent = node.get_parent_node()
            if level == 1:
                assert parent is doc.get_root_node(), cid
            else:
                assert parent.get_cid() == KGGraph.comp_nid_by_subcomp_nid(node.get_nid())[1], cid
                assert not node.get_neighbor_nids(), f"layer-2 node with edges: {cid}"
            assert graph.get_node_by_nid(name, cid) is node

    # 4. image files exist
    for node in graph.iter_components("image"):
        assert os.path.isfile(node.get_component().image_path), node.get_nid()
        # Layer 2 children of an image are its crops: existing files, cid i_<k>_<n>
        for kid in node.get_children_nodes():
            assert kid.get_cid().startswith(node.get_cid() + "_"), kid.get_nid()
            assert os.path.isfile(kid.get_component().image_path), kid.get_nid()

    print("[check] all invariants hold "
          f"({rows} triple rows, {len(actual)} distinct entity edges)")


def show_agent_view(graph: KGGraph, docname: str) -> None:
    """What the FiF agents would see for this entity: prompt serialisations + neighbor hop."""
    doc = graph.get_document_by_docname(docname)
    print(f"\n=== prompt view of {docname} ===")
    idx = 1
    for nid in doc.get_component_nids():
        comp = graph.get_node_by_nid(*nid).get_component()
        prompt, images, idx = comp.serialize_into_prompt(idx)
        print(f"{nid[1]}  (modality {KGGraph.get_top_level_modality(nid)})")
        print(prompt.rstrip())
        if images:
            print(f"   images sent to LLM: {images}")

    print(f"\n=== embedding input examples ===")
    for nid in doc.get_component_nids()[:3]:
        print(graph.get_node_by_nid(*nid).get_component().serialize())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--data-dir", default=None, help="default: data_dir of the dataset config")
    ap.add_argument("--fif-dir", default=None, help="LILaC-style image artifacts (summaries, crops); default: fif_dir of the config")
    ap.add_argument("--no-fif", action="store_true", help="build without image summaries / crops")
    ap.add_argument("--entity", default=None, help="docname to show (default: first entity with images)")
    ap.add_argument("--pickle", default=None, help="optional path to save the built graph")
    args = ap.parse_args()
    cfg = kg_config(args.dataset)
    data_dir = args.data_dir or cfg["data_dir"]
    fif_dir = None if args.no_fif else (args.fif_dir or cfg["fif_dir"])

    source = get_source(cfg["kg_source"])
    graph = KGGraph.from_source(source, data_dir, fif_dir=fif_dir)
    check(graph, source)

    if args.entity is None:
        args.entity = next((n for n in graph.get_docnames()
                            if graph.get_document_by_docname(n).get_components_by_modality("image")),
                           graph.get_docnames()[0])
    print()
    print(graph.describe_entity(args.entity))
    first_table = next(
        (n for n in graph.get_document_by_docname(args.entity).get_components_by_modality("table")
         if isinstance(n.get_component(), RelationTable)),
        None,
    )
    if first_table is not None:
        comp = first_table.get_component()
        tail = comp.tails[0]
        print(f"\nfollowing {comp.relation} ->", tail)
        print(graph.describe_entity(tail, max_rows=5))

    show_agent_view(graph, args.entity)

    if args.pickle:
        t0 = time.time()
        with open(args.pickle, "wb") as fh:
            pickle.dump(graph, fh, protocol=pickle.HIGHEST_PROTOCOL)
        with open(args.pickle, "rb") as fh:
            reloaded = pickle.load(fh)
        n = reloaded.get_rootnode_by_filename(args.entity).get_neighbors()
        print(f"\n[pickle] saved + reloaded {args.pickle} "
              f"({os.path.getsize(args.pickle) / 1e6:.1f} MB, {time.time() - t0:.1f}s); "
              f"{args.entity} has {len(n)} resolvable neighbors after reload")


if __name__ == "__main__":
    main()
