"""Compute all embeddings once and store them in ChromaDB (saved to disk).

The original (inference.py) builds these ChromaDB collections in memory for every question,
over that question's small graph. FB15K-237 is large, so we build them once and reuse them.

Collections (same names and contents as inference.py):
  "entity"        bge-m3 embedding of every node id, e.g. "BOSTON Bt: ENTITY"
                  (inference.py:get_head_entity embeds `name`, which is the node id)
  "Q_collection"  bge-m3 embedding of every non-empty node description
                  (inference.py:get_Q_entity; nodes with an empty description are skipped)
  "images"        CLIP ViT-H/14 embedding of every IMAGE node's pixels. The original does not
                  store these in ChromaDB; it computes CLIP scores on the fly
                  (inference.py:text_to_image_feature). We store them here so they are computed
                  once. Cosine distance gives the same ranking as CLIP's logits.

Embeddings are requested exactly as inference.py:get_embeding does: Ollama's /api/embeddings
endpoint with model "bge-m3" (not normalised), and ChromaDB's default L2 distance.

Re-running resumes: ids already stored in a collection are skipped.

Run:  python fb15k_inference/build_indexes.py
"""
import os
from concurrent.futures import ThreadPoolExecutor

import chromadb
import networkx as nx
import requests
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH_FILE = os.path.join(HERE, "fb15k_graph.graphml")
CHROMA_DIR = os.path.join(HERE, "chroma_db")
IMAGES_DIR = os.path.join(os.path.dirname(HERE), "FB15K-237", "images")

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "bge-m3"
CLIP_MODEL = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

ADD_BATCH = 1000      # rows per ChromaDB add() call
EMBED_WORKERS = 8     # parallel requests to Ollama (does not change the embeddings)
CLIP_BATCH = 16


def get_embedding(text: str) -> list:
    """Same request as inference.py:get_embeding."""
    r = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": text}, timeout=300)
    r.raise_for_status()
    return r.json()["embedding"]


def existing_ids(collection) -> set:
    return set(collection.get(include=[])["ids"])


def build_text_collection(client, name, ids, texts):
    collection = client.get_or_create_collection(name=name)  # default distance: L2, as in inference.py
    done = existing_ids(collection)
    todo = [(i, t) for i, t in zip(ids, texts) if i not in done]
    print(f"[{name}] {len(done)} already stored, {len(todo)} to embed")
    with ThreadPoolExecutor(EMBED_WORKERS) as pool, tqdm(total=len(todo), desc=name) as bar:
        for start in range(0, len(todo), ADD_BATCH):
            chunk = todo[start:start + ADD_BATCH]
            embeddings = list(pool.map(get_embedding, [t for _, t in chunk]))
            ids_chunk = [i for i, _ in chunk]
            collection.add(ids=ids_chunk, embeddings=embeddings, documents=ids_chunk)
            bar.update(len(chunk))
    print(f"[{name}] total stored: {collection.count()}")


def build_image_collection(client, G):
    collection = client.get_or_create_collection(name="images", metadata={"hnsw:space": "cosine"})
    done = existing_ids(collection)
    image_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "IMAGE" and n not in done]
    print(f"[images] {len(done)} already stored, {len(image_nodes)} to embed")
    if not image_nodes:
        return

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(CLIP_MODEL).to(device).eval()
    processor = AutoProcessor.from_pretrained(CLIP_MODEL)

    unreadable = []
    for start in tqdm(range(0, len(image_nodes), CLIP_BATCH), desc="images"):
        ids, images, sources = [], [], []
        for n in image_nodes[start:start + CLIP_BATCH]:
            source = G.nodes[n]["source_id"]
            try:
                images.append(Image.open(os.path.join(IMAGES_DIR, source)).convert("RGB"))
                ids.append(n)
                sources.append(source)
            except Exception as e:
                unreadable.append((source, str(e)))
        if not images:
            continue
        with torch.no_grad():
            # input_data_format: PIL images are height x width x channels. Stating it avoids a
            # crash on tiny images (e.g. 1x1 px), where the channel axis can't be guessed.
            inputs = processor(images=images, return_tensors="pt",
                               input_data_format="channels_last").to(device)
            features = model.get_image_features(**inputs).float().cpu().tolist()
        collection.add(ids=ids, embeddings=features, documents=ids,
                       metadatas=[{"source_id": s} for s in sources])
    print(f"[images] total stored: {collection.count()}  |  unreadable: {len(unreadable)}")
    for source, err in unreadable[:10]:
        print(f"  unreadable: {source} - {err[:80]}")


def main():
    G = nx.read_graphml(GRAPH_FILE)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # "entity": every node id (inference.py:get_head_entity)
    node_ids = list(G.nodes)
    build_text_collection(client, "entity", node_ids, node_ids)

    # "Q_collection": every non-empty description (inference.py:get_Q_entity)
    with_desc = [n for n in G.nodes if G.nodes[n].get("description", "") != ""]
    build_text_collection(client, "Q_collection", with_desc, [G.nodes[n]["description"] for n in with_desc])

    # "images": CLIP image embeddings (inference.py:text_to_image_feature)
    build_image_collection(client, G)

    print(f"Saved to {CHROMA_DIR}")


if __name__ == "__main__":
    main()
