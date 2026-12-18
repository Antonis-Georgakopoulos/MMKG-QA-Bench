"""Find the starting nodes for one question (the first stage of inference.py:main).

Runs the three searches from inference.py with their original prompts and logic:
  A. get_image_feature  LLM extracts visual descriptions from the question -> CLIP top-3
                        images for each -> vision model picks 1 of the 3
  B. get_Q_entity       question vs. node descriptions ("Q_collection") -> top 2
  C. get_head_entity    LLM extracts entity names from the question -> each vs. node ids
                        ("entity") -> top 2 each
Their union is the starting set of the essential graph. Stops there (no answer loop).

Differences from inference.py:
  - Collections come from fb15k_inference/chroma_db (built once by build_indexes.py)
    instead of being rebuilt in memory for each question.
  - LLM and image picker: gpt-6-luna via the OpenAI API, or mistral-small-3.2 via the Mistral API
    (llm_client.py; original: Qwen2.5-72B, Gemini 1.5 Flash).
    Reasoning is turned off to allow the original sampling settings; frequency_penalty=0.5
    is dropped.
  - The image file path comes from the node's source_id instead of the MMQA image list.

Run:  python fb15k_inference/starting_nodes.py --questions Q.jsonl            # first question
      python fb15k_inference/starting_nodes.py --questions Q.jsonl --index 4  # 5th question
"""
import argparse
import base64
import json
import os
import re
import sys

import chromadb
import networkx as nx
import requests
import torch
from dotenv import load_dotenv
from transformers import AutoModel, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
from prompt import HEAD_NODE_PROMPT, IMAGE_FEATURE_PROMPT as ORIGINAL_IMAGE_FEATURE_PROMPT, SELECT_IMAGE_PROMPT  # noqa: E402

# Original prompt + one extra rule. Without it, a single image described in several clauses
# (e.g. separated by ':' or ';') gets split into one item per clause, and each item is then
# searched as if it were a different image.
_LAST_RULE = ("6. Do not include any explanations or commentary in your output, only the list of "
              "extracted descriptions wrapped in <|Answer|> and <|\\Answer|> tags.")
assert _LAST_RULE in ORIGINAL_IMAGE_FEATURE_PROMPT
IMAGE_FEATURE_PROMPT = ORIGINAL_IMAGE_FEATURE_PROMPT.replace(
    _LAST_RULE,
    _LAST_RULE + "\n7. Keep all details describing the same image together as one item; "
                 "only split when the question refers to different images.")

GRAPH_FILE = os.path.join(HERE, "fb15k_graph.graphml")
CHROMA_DIR = os.path.join(HERE, "chroma_db")
OUTPUT_DIR = os.path.join(HERE, "outputs")
IMAGES_DIR = os.path.join(REPO_ROOT, "FB15K-237", "images")
# The benchmark questions (default: point questions; pass --questions for the others)
QUESTIONS_DIR = os.path.join(os.path.dirname(os.path.dirname(REPO_ROOT)), "qa_generation_outputs",
                             "FB15K-237", "generated_questions", "gpt-6.1-sol")
QUESTIONS_FILE = os.path.join(QUESTIONS_DIR, "point_questions.jsonl")

LLM_MODEL = "gpt-6-luna"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "bge-m3"
CLIP_MODEL = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

load_dotenv(os.path.join(REPO_ROOT, ".env"))
from llm_client import Client  # noqa: E402
client = Client()  # OpenAI for gpt-*, Mistral for mistral-* (OPENAI_API_KEY / MISTRAL_API_KEY)
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
clip_model = AutoModel.from_pretrained(CLIP_MODEL).to(device).eval()
clip_processor = AutoProcessor.from_pretrained(CLIP_MODEL)


# ---- Model calls (replace util/request.py and inference.py:get_embeding) ------
def text_request(prompt: str) -> str:
    """util/request.py:text_request settings: temperature 0.1, top_p 0.1, max_tokens 512."""
    r = client.chat.completions.create(
        model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
        reasoning_effort="none", temperature=0.1, top_p=0.1, max_tokens=512)
    return r.choices[0].message.content


def image_select(prompt: str, image_paths: list) -> str:
    """Replaces util/request.py:gemini_select: the prompt followed by the images, in order."""
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        with open(p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    r = client.chat.completions.create(
        model=LLM_MODEL, messages=[{"role": "user", "content": content}], reasoning_effort="none")
    return r.choices[0].message.content


def get_embeding(prompt: str) -> list:
    """Same request as inference.py:get_embeding."""
    r = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": prompt}, timeout=300)
    r.raise_for_status()
    return r.json()["embedding"]


CLIP_TEXT_MAX_LENGTH = 77  # inference.py uses 16; raised to CLIP's maximum so long descriptions aren't cut


def clip_text_embedding(text: str) -> list:
    """Same text settings as inference.py:text_to_image_feature (padded, truncated),
    except max_length (see CLIP_TEXT_MAX_LENGTH)."""
    inputs = clip_processor(text=[text], max_length=CLIP_TEXT_MAX_LENGTH, padding="max_length",
                            truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        return clip_model.get_text_features(**inputs)[0].float().cpu().tolist()


# ---- Copied from inference.py -------------------------------------------------
def str_to_dict_list(str_dict_list):
    try:
        return json.loads(str_dict_list)
    except json.JSONDecodeError:
        return None


def extract_answer_list(text, answer_pattern=r'<\|Answer\|>([\s\S]*?)<\|\\Answer\|>'):
    answers = []
    for item in re.findall(answer_pattern, text):
        item = item.strip()
        try:
            item_list = str_to_dict_list(item)
            if item_list is not None:
                answers.append(item_list)
        except (ValueError, SyntaxError):
            pass
    return answers[0] if answers else []


def graph_to_str(graph):
    output, text_nodes, image_nodes, table_nodes = [], [], [], []
    for node_id, node_data in graph.nodes(data=True):
        node_info = {'id': node_id, 'name': node_data.get('entity_name', ''),
                     'type': node_data.get('type', ''), 'description': node_data.get('description', '')}
        if node_id.endswith('IMAGE'):
            image_nodes.append(node_info)
        elif node_id.endswith('TABLE'):
            table_nodes.append(node_info)
        else:
            text_nodes.append(node_info)
    output.append("======= BEGIN: TEXT NODES BLOCK =======")
    for node in text_nodes:
        if node['name'] and node['type']:
            output += [f"Name: {node['name']}", f"Type: {node['type']}",
                       f"Description: {node['description']}", "---"]
    output += ["======= END: TEXT NODES BLOCK =======", "", "======= BEGIN: IMAGE NODES BLOCK ======="]
    for node in image_nodes:
        if node['name']:
            output += [f"Name: {node['name']}", "Type: image", f"Description: {node['description']}", "---"]
    output += ["======= END: IMAGE NODES BLOCK =======", "", "======= BEGIN: TABLE NODES BLOCK ======="]
    for node in table_nodes:
        if node['name']:
            output += [f"Name: {node['name']}", "Type: table", f"Description: {node['description']}", "---"]
    output += ["======= END: TABLE NODES BLOCK =======", "", "======= BEGIN: RELATIONSHIPS BLOCK ======="]
    for a, b, edge_data in graph.edges(data=True):
        src, tgt = graph.nodes[a], graph.nodes[b]
        if src.get('entity_name') and tgt.get('entity_name'):
            output.append(f"Node 1 Name: {src['entity_name']}")
            if src.get('type') and src.get('type') != 'unspecified':
                output.append(f"Node 1 Type: {src['type']}")
            output.append(f"Node 2 Name: {tgt['entity_name']}")
            if tgt.get('type') and tgt.get('type') != 'unspecified':
                output.append(f"Node 2 Type: {tgt['type']}")
            if edge_data.get('description') and edge_data.get('description') != 'unspecified':
                output.append(f"Relationship between Node 1 and Node 2: {edge_data['description']}")
            output.append("----------")
    output.append("======= END: RELATIONSHIPS BLOCK =======")
    return '\n'.join(output)


# ---- A. Image search (inference.py:get_image_feature) -------------------------
def get_image_feature(question, G, image_collection, log):
    image_first_list = []
    response = text_request(IMAGE_FEATURE_PROMPT.replace("{question}", question))
    log["A_llm_response"] = response
    image_feature_list = extract_answer_list(response)
    log["A_image_features"] = image_feature_list
    log["A_searches"] = []
    if len(image_feature_list) == 0:
        return []

    for item in image_feature_list:
        entry = {"feature": item}
        log["A_searches"].append(entry)
        try:
            # CLIP top-3 images for this feature
            result = image_collection.query(query_embeddings=[clip_text_embedding(item)], n_results=3)
            image_first = result["ids"][0]
            if not image_first:
                continue
            entry["clip_top3"] = [G.nodes[n]["source_id"] for n in image_first]
            image_first_path_list = [os.path.join(IMAGES_DIR, G.nodes[n]["source_id"]) for n in image_first]

            try:
                if len(image_first_path_list) >= 3:
                    temp_prompt = SELECT_IMAGE_PROMPT.replace("{description}", item)
                    result = image_select(temp_prompt, image_first_path_list).lower().strip()
                else:
                    result = "answer:1"
                entry["picker_response"] = result

                if "answer:1" in result.replace(" ", ""):
                    selected_index = 0
                elif "answer:2" in result.replace(" ", ""):
                    selected_index = 1
                elif "answer:3" in result.replace(" ", ""):
                    selected_index = 2
                else:
                    # As in inference.py: an unparseable pick discards ALL image results.
                    entry["selected"] = None
                    image_first_list = []
                    return image_first_list
                final_image = image_first[selected_index]
                G.nodes[final_image]['description'] = f'This image matches the description in the question "{item}"'
                entry["selected"] = G.nodes[final_image]["source_id"]
                image_first_list.append(final_image)
            except Exception as ex:
                entry["picker_error"] = str(ex)
                if image_first:
                    image_first_list.append(image_first[0])
        except Exception as e:
            entry["error"] = str(e)
            continue
    return image_first_list


# ---- B. Question vs. descriptions (inference.py:get_Q_entity) ------------------
def get_Q_entity(question, q_collection, log):
    results = q_collection.query(query_embeddings=[get_embeding(question.strip("\""))], n_results=2)
    question_entity = list(set(item for sublist in results['documents'] for item in sublist))
    log["B_q_entity"] = question_entity
    return question_entity


# ---- C. Named entities (inference.py:get_head_entity) --------------------------
def get_head_entity(question, entity_collection, log):
    response = text_request(HEAD_NODE_PROMPT.replace("{question}", question))
    log["C_llm_response"] = response
    start_list = extract_answer_list(response)
    log["C_entities_extracted"] = start_list
    query_embeddings = [get_embeding(item) for item in start_list]
    if len(query_embeddings) == 0:
        query_embeddings.append(get_embeding(question))
    results = entity_collection.query(query_embeddings=query_embeddings, n_results=2)
    first_entity = list(set(item for sublist in results['documents'] for item in sublist))
    log["C_head_entity"] = first_entity
    return first_entity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=QUESTIONS_FILE, help="questions .jsonl file (default: point questions)")
    ap.add_argument("--index", type=int, default=0, help="0-based line in the questions file")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        qa = [json.loads(line) for line in f if line.strip()][args.index]
    question = qa["question"]

    G = nx.read_graphml(GRAPH_FILE)
    chroma = chromadb.PersistentClient(path=CHROMA_DIR)
    image_collection = chroma.get_collection("images")
    q_collection = chroma.get_collection("Q_collection")
    entity_collection = chroma.get_collection("entity")

    log = {"qa_id": qa["qa_id"], "question": question}
    image_first_list = get_image_feature(question, G, image_collection, log)
    question_entity = get_Q_entity(question, q_collection, log)
    head_entity = get_head_entity(question, entity_collection, log)
    first_entity = list(set(head_entity + question_entity + image_first_list))

    essential_graph = nx.Graph()
    for entity in first_entity:
        essential_graph.add_node(entity, **G.nodes[entity])
    graph_text = graph_to_str(essential_graph)
    log.update(A_image_first_list=image_first_list, first_entity=first_entity, graph_text=graph_text)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_file = os.path.join(OUTPUT_DIR, f"{qa['qa_id']}_starting_nodes.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(f"Question: {question}\n")
    print("A. Image search")
    print("   LLM extracted:", log["A_image_features"])
    for e in log["A_searches"]:
        print(f"   - {e['feature']!r}")
        print(f"     CLIP top-3: {e.get('clip_top3')}")
        print(f"     Picker said: {e.get('picker_response')!r} -> selected: {e.get('selected')}")
    print("   Result:", image_first_list)
    print("\nB. Question vs. descriptions:", question_entity)
    print("\nC. Named entities")
    print("   LLM extracted:", log["C_entities_extracted"])
    print("   Result:", head_entity)
    print("\nStarting nodes:", first_entity)
    print("\n" + graph_text)
    print(f"\nSaved: {out_file}")


if __name__ == "__main__":
    main()
