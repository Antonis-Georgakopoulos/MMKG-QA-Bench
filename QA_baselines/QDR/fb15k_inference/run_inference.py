"""Full inference for one question: starting nodes -> loop (max 5 rounds) -> final answer.

Starting nodes come from starting_nodes.py (searches A, B, C). The loop and the final answer
are ported from inference.py:main (lines 349-447), keeping the prompts and logic:

  each round:
    1. DETERMINE_ANSWER_PROMPT  "can the question be answered from the essential graph?"
                                Yes -> leave the loop
    2. IMAGEQ_PROMPT            LLM writes questions for image nodes; a vision model answers
                                each one (IMAGE_QA_PROMPT) and the answer is appended to that
                                image node's description
    3. expand                   add ALL neighbours of every node from the full graph, with edges
    (4. tables                  skipped: FB15K-237 has no table nodes)
  final answer:
    said Yes   -> GET_FINAL_ANSWER_PROMPT on the LLM's reasoning
    5 rounds   -> LLM_ANSWER_PROMPT on the essential graph

Differences from inference.py:
  - Image QA model: gpt-6-luna (original: LLaVA 34B), reasoning off, temperature 0 as in the original.
  - Expansion is kept exactly as the original (no cap). If a prompt no longer fits the model's
    context, the question stops there and the error is recorded.

Run:  python fb15k_inference/run_inference.py --questions Q.jsonl --index 0
"""
import argparse
import base64
import json
import os
import re

import chromadb
import networkx as nx
import openai

import starting_nodes as sn
from prompt import (DETERMINE_ANSWER_PROMPT, GET_FINAL_ANSWER_PROMPT, IMAGE_QA_PROMPT,
                    IMAGEQ_PROMPT, LLM_ANSWER_PROMPT)

MAX_ROUNDS = 5

# Which pipeline step / round is running. Read by run_eval.py to attribute token usage.
CURRENT = {"step": None, "round": 0}


class ContextTooLarge(Exception):
    pass


CONTEXT_LIMIT = {"gpt-6-luna": 922_000, "mistral-small-3.2": 128_000}  # input tokens accepted by the API


def text_request(prompt: str) -> str:
    """sn.text_request, but turns a context-length error into ContextTooLarge.

    A prompt whose estimate (chars / 4) is already past the model's limit is not sent: the API
    would reject it anyway, or work on it for minutes and time out (502/504) on FB15K-237's
    multi-million-token prompts. Borderline prompts are still sent and judged by the API."""
    limit = CONTEXT_LIMIT.get(sn.LLM_MODEL)
    if limit and len(prompt) // 4 > limit:
        raise ContextTooLarge(f"not sent: ~{len(prompt) // 4:,} tokens > {sn.LLM_MODEL} limit of {limit:,}")
    try:
        return sn.text_request(prompt)
    except openai.BadRequestError as e:
        msg = str(e).lower()
        if "context" in msg or "too long" in msg or "maximum" in msg or "token" in msg:
            raise ContextTooLarge(str(e)[:500])
        raise
    except openai.UnprocessableEntityError as e:
        # mistral-small-3.2 answers an over-long prompt with a bare 422 (no "context" in the
        # message). Count it as too large only if the prompt is past its 128k-token window.
        if len(prompt) // 4 > 128_000:
            raise ContextTooLarge(f"~{len(prompt) // 4:,} tokens > 128k window: {str(e)[:400]}")
        raise


def get_answer(image_title: str, image_path: str, question: str):
    """inference.py:get_answer, with gpt-6-luna instead of LLaVA 34B."""
    prompt = IMAGE_QA_PROMPT.replace("{question}", question).replace("{title}", image_title)
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        r = sn.client.chat.completions.create(
            model=sn.LLM_MODEL, reasoning_effort="none", temperature=0.0,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
        return r.choices[0].message.content
    except Exception as e:
        print(e)
        return None


def size(text: str) -> dict:
    return {"chars": len(text), "approx_tokens": len(text) // 4}


def run_question(qa, G, chroma, on_graph=None, log=None):
    """Run one question and return its log. on_graph(round, essential_graph), if given, is
    called at the start of every round and once more after the loop (round = rounds + 1).
    If `log` is given it is filled in place, so the caller keeps it even if a call crashes."""
    question = qa["question"]
    print(f"Question: {question}\n")
    nodes = G.nodes(data=True)

    # ---- Starting nodes (searches A, B, C) ----
    log = {} if log is None else log
    log.update(qa_id=qa["qa_id"], question=question, gold_answer=qa.get("answer"))
    CURRENT.update(step="image_feature", round=0)
    image_first_list = sn.get_image_feature(question, G, chroma.get_collection("images"), log)
    question_entity = sn.get_Q_entity(question, chroma.get_collection("Q_collection"), log)
    CURRENT.update(step="head_entity", round=0)
    head_entity = sn.get_head_entity(question, chroma.get_collection("entity"), log)
    first_entity = list(set(head_entity + question_entity + image_first_list))
    log["first_entity"] = first_entity
    print("Starting nodes:", first_entity)

    essential_graph = nx.Graph()
    irrelation_graph = []  # as in inference.py: never filled
    for entity in first_entity:
        essential_graph.add_node(entity, **nodes[entity])

    # ---- Loop (inference.py lines 373-436) ----
    log["rounds"] = []
    k = 0
    result = ""
    stopped_reason = None
    try:
        while k < MAX_ROUNDS:
            rnd = {"round": k + 1,
                   "graph_before": {"nodes": essential_graph.number_of_nodes(),
                                    "edges": essential_graph.number_of_edges()}}
            log["rounds"].append(rnd)
            CURRENT["round"] = k + 1
            if on_graph:
                on_graph(k + 1, essential_graph)

            # 1. Can the question be answered?
            temp = DETERMINE_ANSWER_PROMPT.replace("{question}", question)
            temp = temp.replace("{GraphML}", sn.graph_to_str(essential_graph))
            rnd["determine_prompt_size"] = size(temp)
            CURRENT["step"] = "determine"
            print(f"\n--- Round {k + 1}: graph {rnd['graph_before']}, prompt ~{rnd['determine_prompt_size']['approx_tokens']} tokens")
            result = text_request(temp)
            rnd["determine_response"] = result
            print("Determine:", result.strip().replace("\n", " | ")[:400])
            try:
                answer = re.search(r"Answer:\s*(Yes|No)", result, re.IGNORECASE).group(1).capitalize()
                if answer == "Yes":
                    rnd["decision"] = "Yes"
                    break
            except Exception:
                pass
            rnd["decision"] = "No"

            # 2. Ask questions about image nodes
            temp = IMAGEQ_PROMPT.replace("{question}", question)
            temp = temp.replace("{GraphML}", sn.graph_to_str(essential_graph))
            CURRENT["step"] = "image_question"
            response = text_request(temp)
            rnd["imageq_response"] = response
            images_question_list = sn.extract_answer_list(response)
            rnd["image_questions"] = images_question_list
            rnd["image_answers"] = []
            CURRENT["step"] = "image_qa"
            try:
                if len(images_question_list) != 0:
                    for item in images_question_list:
                        for q_image_entity_name, image_question in item.items():
                            for node in essential_graph.nodes(data=True):
                                if (node[1]['entity_name'].strip('"') == q_image_entity_name.strip('"')
                                        and node[1]['type'] == "IMAGE"):
                                    image_path = os.path.join(sn.IMAGES_DIR, node[1]['source_id'])
                                    ans = get_answer(node[1]['entity_name'], image_path, image_question)
                                    rnd["image_answers"].append({"image": node[1]['source_id'],
                                                                 "question": image_question, "answer": ans})
                                    if ans is not None and ans != "":
                                        node[1]['description'] += image_question + "\nAnswer: " + ans
                                        break
            except Exception as e:
                print(e)
            print("Image questions:", images_question_list)
            for a in rnd["image_answers"]:
                print(f"   {a['image']}: {a['answer']!r}")

            # 3. Expand: add all neighbours from the full graph
            for node in list(essential_graph.nodes):
                if G.has_node(node):
                    for neighbor in list(G.neighbors(node)):
                        if (not essential_graph.has_node(neighbor) and
                                nodes[node]['entity_name'] not in irrelation_graph):
                            essential_graph.add_node(neighbor, **nodes[neighbor])
                        if (essential_graph.has_node(node) and essential_graph.has_node(neighbor)
                                and not essential_graph.has_edge(node, neighbor)):
                            essential_graph.add_edge(node, neighbor, **G.edges[node, neighbor])
            rnd["graph_after"] = {"nodes": essential_graph.number_of_nodes(),
                                  "edges": essential_graph.number_of_edges()}
            print("After expansion:", rnd["graph_after"])

            # 4. Tables: none in FB15K-237
            k += 1

        # ---- Final answer (inference.py lines 437-444) ----
        if on_graph and k == MAX_ROUNDS:
            on_graph(k + 1, essential_graph)
        CURRENT["step"] = "final_answer"
        if k == MAX_ROUNDS:
            temp = LLM_ANSWER_PROMPT.replace("{question}", question)
            temp = temp.replace("{GraphML}", sn.graph_to_str(essential_graph))
            log["final_prompt"] = "LLM_ANSWER_PROMPT"
        else:
            my_answer = re.sub(r'^\s*Answer:\s*(Yes|No)\s*$', '', result, flags=re.MULTILINE)
            temp = GET_FINAL_ANSWER_PROMPT.replace("{question}", question).replace("{my_answer}", my_answer)
            log["final_prompt"] = "GET_FINAL_ANSWER_PROMPT"
        log["final_prompt_size"] = size(temp)
        final_answer = text_request(temp)
    except ContextTooLarge as e:
        stopped_reason = f"Context too large in round {k + 1}: {e}"
        final_answer = None
        print("\nSTOPPED:", stopped_reason)

    log.update(k=k, final_answer=final_answer, stopped_reason=stopped_reason,
               graph=sn.graph_to_str(essential_graph) if essential_graph.number_of_nodes() < 2000 else
               f"<{essential_graph.number_of_nodes()} nodes, not saved>")
    log["essential_graph_size"] = {"nodes": essential_graph.number_of_nodes(),
                                   "edges": essential_graph.number_of_edges()}
    print(f"\nRounds used: {k}  |  final answer: {final_answer!r}  |  gold: {qa.get('answer')!r}")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=sn.QUESTIONS_FILE, help="questions .jsonl file (default: point questions)")
    ap.add_argument("--index", type=int, default=0, help="0-based line in the questions file")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        qa = [json.loads(line) for line in f if line.strip()][args.index]
    G = nx.read_graphml(sn.GRAPH_FILE)
    chroma = chromadb.PersistentClient(path=sn.CHROMA_DIR)

    log = run_question(qa, G, chroma)

    os.makedirs(sn.OUTPUT_DIR, exist_ok=True)
    out_file = os.path.join(sn.OUTPUT_DIR, f"{qa['qa_id']}_inference.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
