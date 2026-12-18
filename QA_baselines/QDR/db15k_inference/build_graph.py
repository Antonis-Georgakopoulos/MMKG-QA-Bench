"""Convert DB15K into the graph format the pipeline's inference reads.

Same node/edge fields as construct.py produces:
  Entity node  id "NAME Bt: ENTITY", entity_name, type="ENTITY",
               description = "attribute1: value1, attribute2: value2, ..." (DB15K literal values),
               source_id = DBpedia URI
  Image node   id "NAME [image path] Bt: IMAGE", entity_name, type="IMAGE",
               description = generated caption from images_db15k.jsonl (as construct.py reads
               MMQA's image_description/<id>.txt), source_id = image path under DB15K/images
  Edge         description = "relation (Subject → Object)"; several relations between the
               same two nodes are joined with newlines, as construct.py does.
               Image edges: "<name> 's picture", as construct.py does.

Run:  python db15k_inference/build_graph.py
"""
import collections
import json
import os
import re
import urllib.parse

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
DB15K = os.path.join(os.path.dirname(HERE), "DB15K")
ENTITY_TRIPLES = os.path.join(DB15K, "DB15K_EntityTriples.txt")
NUMERICAL_TRIPLES = os.path.join(DB15K, "DB15K_NumericalTriples.txt")
IMAGE_INDEX = os.path.join(DB15K, "DB15K_ImageIndex.txt")
IMAGES_DIR = os.path.join(DB15K, "images")
CAPTIONS_FILE = os.path.join(os.path.dirname(HERE), "images_db15k.jsonl")
OUT_FILE = os.path.join(HERE, "db15k_graph.graphml")

# <s> <p> <o> .
ENTITY_RE = re.compile(r'^<([^>]*)>\s+<([^>]*)>\s+<([^>]*)>\s*\.\s*$')
# <s> <p> "value"^^<datatype> .     (36 lines instead use: <s>\t<p>\tvalue)
LITERAL_RE = re.compile(r'^<([^>]*)>\s+<([^>]*)>\s+"([^"]*)"(?:\^\^<[^>]*>)?\s*\.\s*$')
LITERAL_TAB_RE = re.compile(r'^<([^>]*)>\t<([^>]*)>\t(.+?)\s*$')


def short(uri: str) -> str:
    """'http://dbpedia.org/ontology/countySeat' -> 'countySeat'."""
    return re.split(r"[/#]", uri)[-1]


def name_from_uri(uri: str) -> str:
    """'http://dbpedia.org/resource/Suffolk_County,_Massachusetts' -> 'Suffolk County, Massachusetts'
    (same idea as construct.py:extract_entity_by_wikiurl)."""
    return urllib.parse.unquote(uri.split("/resource/")[-1]).replace("_", " ")


def main():
    # ---- Read DB15K ----
    triples = []
    with open(ENTITY_TRIPLES, encoding="utf-8") as f:
        for line in f:
            m = ENTITY_RE.match(line)
            if m:
                triples.append(m.groups())

    attributes = collections.defaultdict(list)
    with open(NUMERICAL_TRIPLES, encoding="utf-8") as f:
        for line in f:
            m = LITERAL_RE.match(line) or LITERAL_TAB_RE.match(line)
            if m:
                s, p, v = m.groups()
                attributes[s].append((short(p), v))

    image_folders = collections.defaultdict(list)  # a few entities have 2 image folders
    with open(IMAGE_INDEX, encoding="utf-8") as f:
        for line in f:
            uri, folder = line.rstrip("\n").split("\t")
            image_folders[uri.strip("<>")].append(folder)

    # ---- Entity nodes ----
    uris = set(attributes) | set(image_folders)
    for s, _, o in triples:
        uris.update((s, o))

    G = nx.Graph()
    node_of = {}
    for uri in sorted(uris):
        name = name_from_uri(uri)
        node_id = f"{name.upper()} Bt: ENTITY"
        if node_id in G:  # two URIs whose names only differ in letter case
            node_id = f"{name.upper()} <{uri}> Bt: ENTITY"
        node_of[uri] = node_id
        description = ", ".join(f"{attr}: {value}" for attr, value in attributes.get(uri, []))
        G.add_node(node_id, entity_name=name, type="ENTITY", description=description, source_id=uri)

    # ---- Relation edges ----
    for s, p, o in triples:
        a, b = node_of[s], node_of[o]
        relation = f"{short(p)} ({G.nodes[a]['entity_name']} → {G.nodes[b]['entity_name']})"
        if G.has_edge(a, b):
            edge = G.edges[a, b]
            if relation not in edge["description"].split("\n"):
                edge["description"] += "\n" + relation
                edge["weight"] += 1.0
        else:
            G.add_edge(a, b, weight=1.0, description=relation, source_id=s)

    # ---- Image captions, keyed by "DBIMGxxxxx/file.jpg" ----
    captions = {}
    with open(CAPTIONS_FILE, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            captions["/".join(row["image_path"].split("/")[-2:])] = row["summary"]

    # ---- Image nodes: one per image file ----
    n_images = n_captioned = 0
    for uri, folders in image_folders.items():
        entity_node = node_of[uri]
        name = G.nodes[entity_node]["entity_name"]
        for folder in folders:
            folder_path = os.path.join(IMAGES_DIR, folder)
            if not os.path.isdir(folder_path):
                continue
            for fname in sorted(os.listdir(folder_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                path = f"{folder}/{fname}"
                image_node = f"{name.upper()} [{path}] Bt: IMAGE"
                caption = captions.get(path, "")
                n_captioned += bool(caption)
                G.add_node(image_node, entity_name=name, type="IMAGE", description=caption, source_id=path)
                G.add_edge(entity_node, image_node, weight=1.0, description=f"{name} 's picture")
                n_images += 1

    nx.write_graphml(G, OUT_FILE)
    print(f"Entity nodes: {len(node_of)}  |  image nodes: {n_images} ({n_captioned} with caption)  |  "
          f"edges: {G.number_of_edges()}")
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
