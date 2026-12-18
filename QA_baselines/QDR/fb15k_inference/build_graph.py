"""Convert FB15K-237 into the graph format the pipeline's inference reads.

Same node/edge fields as construct.py produces (and as db15k_inference/build_graph.py):
  Entity node  id "NAME Bt: ENTITY", entity_name (from FB15K_EntityNames.txt), type="ENTITY",
               description = "attribute1: value1, attribute2: value2, ..." (FB15K numerical
               values, attribute as the Freebase id, e.g. "location.geocode.longitude"),
               source_id = Freebase mid, e.g. "/m/06rf7"
  Image node   id "NAME [image path] Bt: IMAGE", entity_name, type="IMAGE",
               description = generated caption from images_fb15k.jsonl (as construct.py reads
               MMQA's image_description/<id>.txt), source_id = image path under FB15K-237/images
  Edge         description = "relation (Subject → Object)", relation kept as the raw Freebase
               path, e.g. "/people/person/nationality (Angela Merkel → Germany)"; several
               relations between the same two nodes are joined with newlines, as construct.py does.
               Image edges: "<name> 's picture", as construct.py does.

Run:  python fb15k_inference/build_graph.py
"""
import collections
import json
import os
import re

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
FB15K = os.path.join(os.path.dirname(HERE), "FB15K-237")
ENTITY_NAMES = os.path.join(FB15K, "FB15K_EntityNames.txt")
ENTITY_TRIPLES = os.path.join(FB15K, "FB15K_EntityTriples.txt")
NUMERICAL_TRIPLES = os.path.join(FB15K, "FB15K_NumericalTriples.txt")
IMAGE_INDEX = os.path.join(FB15K, "FB15K_ImageIndex.txt")
IMAGES_DIR = os.path.join(FB15K, "images")
CAPTIONS_FILE = os.path.join(os.path.dirname(HERE), "images_fb15k.jsonl")
OUT_FILE = os.path.join(HERE, "fb15k_graph.graphml")

# /m/a /relation/path /m/b .
ENTITY_RE = re.compile(r'^(\S+)\s+(\S+)\s+(\S+)\s*\.\s*$')
# /m/a \t <http://rdf.freebase.com/ns/attribute.id> \t value
LITERAL_RE = re.compile(r'^(\S+)\t<http://rdf\.freebase\.com/ns/([^>]*)>\t(.+?)\s*$')


def main():
    # ---- Read FB15K-237 ----
    names = {}
    with open(ENTITY_NAMES, encoding="utf-8") as f:
        for line in f:
            mid, name = line.rstrip("\n").split("\t", 1)
            names[mid] = name

    triples = []
    with open(ENTITY_TRIPLES, encoding="utf-8") as f:
        for line in f:
            m = ENTITY_RE.match(line)
            if m:
                triples.append(m.groups())

    attributes = collections.defaultdict(list)
    with open(NUMERICAL_TRIPLES, encoding="utf-8") as f:
        for line in f:
            m = LITERAL_RE.match(line)
            if m:
                s, p, v = m.groups()
                attributes[s].append((p, v))

    image_folders = collections.defaultdict(list)
    with open(IMAGE_INDEX, encoding="utf-8") as f:
        for line in f:
            mid, folder = line.rstrip("\n").split("\t")
            image_folders[mid].append(folder)

    # ---- Entity nodes ----
    mids = set(names) | set(attributes) | set(image_folders)
    for s, _, o in triples:
        mids.update((s, o))

    G = nx.Graph()
    node_of = {}
    for mid in sorted(mids):
        name = names.get(mid, mid)
        node_id = f"{name.upper()} Bt: ENTITY"
        if node_id in G:  # two entities with the same name (e.g. "Nixon (film)")
            node_id = f"{name.upper()} <{mid}> Bt: ENTITY"
        node_of[mid] = node_id
        description = ", ".join(f"{attr}: {value}" for attr, value in attributes.get(mid, []))
        G.add_node(node_id, entity_name=name, type="ENTITY", description=description, source_id=mid)

    # ---- Relation edges ----
    for s, p, o in triples:
        a, b = node_of[s], node_of[o]
        relation = f"{p} ({G.nodes[a]['entity_name']} → {G.nodes[b]['entity_name']})"
        if G.has_edge(a, b):
            edge = G.edges[a, b]
            if relation not in edge["description"].split("\n"):
                edge["description"] += "\n" + relation
                edge["weight"] += 1.0
        else:
            G.add_edge(a, b, weight=1.0, description=relation, source_id=s)

    # ---- Image captions, keyed by "FBIMGxxxxx/file.jpg" ----
    captions = {}
    with open(CAPTIONS_FILE, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            captions["/".join(row["image_path"].split("/")[-2:])] = row["summary"] or ""

    # ---- Image nodes: one per image file ----
    n_images = n_captioned = 0
    missing_folders = 0
    for mid, folders in image_folders.items():
        entity_node = node_of[mid]
        name = G.nodes[entity_node]["entity_name"]
        for folder in folders:
            folder_path = os.path.join(IMAGES_DIR, folder)
            if not os.path.isdir(folder_path):
                missing_folders += 1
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
          f"edges: {G.number_of_edges()}  |  image folders missing on disk: {missing_folders}")
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
