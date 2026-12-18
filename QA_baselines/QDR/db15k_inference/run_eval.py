"""Run the pipeline (run_inference.run_question) on every question in point_questions.jsonl.

Writes one JSON line per question to outputs/eval_results.jsonl (and the full log of each
question to outputs/eval_logs/). Re-running skips questions already in the results file.

Tracked per question:
  tokens / calls / cost   per step, per round and in total (usage reported by the API)
  end_to_end_time_s       wall time for the whole question; time per round
  images                  picked image(s) vs. the gold image; gold image in CLIP top-3;
                          round in which the gold image / another image of the gold entity
                          entered the essential graph (round 1 = starting nodes)
  rounds                  nodes, edges, tokens per round
  status / stop_round     answered | max_rounds | context_too_large | error

Langfuse: one trace per question with total tokens, cost and time only.
Tags: "evaluation", "query_driven_graphrag", "<question id>".

Run:  python db15k_inference/run_eval.py               # all questions
      python db15k_inference/run_eval.py --limit 2     # first 2 (not yet done) questions
"""
import argparse
import json
import os
import re
import time
import traceback

import chromadb
import networkx as nx
from langfuse import get_client, propagate_attributes

import run_inference as ri
import starting_nodes as sn

# gpt-6-luna list price, USD per 1M tokens
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50

RESULTS_FILE = os.path.join(sn.OUTPUT_DIR, "eval_results.jsonl")
LOGS_DIR = os.path.join(sn.OUTPUT_DIR, "eval_logs")

CALLS = []  # every LLM call of the current question


def cost(inp, out):
    """USD at gpt-6-luna list price; None for other models (no price known)."""
    if sn.LLM_MODEL != "gpt-6-luna":
        return None
    return round(inp / 1e6 * PRICE_INPUT + out / 1e6 * PRICE_OUTPUT, 6)


# ---- Record every LLM call (tokens, step, round) -------------------------------------
_create = sn.client.chat.completions.create


def _recorded_create(*args, **kwargs):
    call = {"step": ri.CURRENT["step"], "round": ri.CURRENT["round"],
            "input_tokens": 0, "output_tokens": 0, "error": None}
    CALLS.append(call)
    try:
        r = _create(*args, **kwargs)
    except Exception as e:
        call["error"] = str(e)[:300]
        raise
    if r.usage:
        call["input_tokens"] = r.usage.prompt_tokens or 0
        call["output_tokens"] = r.usage.completion_tokens or 0
    return r


sn.client.chat.completions.create = _recorded_create

# The image picker is called inside get_image_feature: give it its own step name.
_image_select = sn.image_select


def _tagged_image_select(*args, **kwargs):
    previous = ri.CURRENT["step"]
    ri.CURRENT["step"] = "image_pick"
    try:
        return _image_select(*args, **kwargs)
    finally:
        ri.CURRENT["step"] = previous


sn.image_select = _tagged_image_select


def summarise(calls):
    inp = sum(c["input_tokens"] for c in calls)
    out = sum(c["output_tokens"] for c in calls)
    return {"llm_calls": len(calls), "input_tokens": inp, "output_tokens": out, "cost_usd": cost(inp, out)}


def crash_message(e, log):
    """Where the crash happened (round, step, prompt size, graph size) + a short error text."""
    text = str(e)
    m = re.search(r"<title>(.*?)</title>", text)  # proxy HTML error pages
    short = f"{type(e).__name__}: {m.group(1) if m else text[:300]}"
    step = CALLS[-1]["step"] if CALLS else ri.CURRENT["step"]
    rounds = log.get("rounds", [])
    if ri.CURRENT["round"] == 0 or not rounds:
        return f"Starting nodes ({step}): {short}"
    r = rounds[-1]
    tokens = r.get("determine_prompt_size", {}).get("approx_tokens")
    return (f"Round {r['round']} ({step}), prompt ~{tokens:,} tokens "
            f"(graph {r['graph_before']['nodes']:,} nodes): {short}")


# ---- One question --------------------------------------------------------------------
def evaluate(qa, G, chroma, uri_to_node, image_of_source):
    gold_source = qa["image_ids_used"][0].removeprefix("image:")
    gold_image = image_of_source.get(gold_source)
    gold_entity = uri_to_node.get(qa["supporting_subgraph"]["image_edges"][0]["subject"])
    entity_images = {n for n in G.neighbors(gold_entity)
                     if G.nodes[n]["type"] == "IMAGE"} if gold_entity else set()
    other_entity_images = entity_images - {gold_image}

    tracking = {"gold_image_round": None, "same_entity_image_round": None,
                "same_entity_images_found": [], "round_start": {}}

    def on_graph(rnd, essential_graph):
        tracking["round_start"][rnd] = time.time()
        if tracking["gold_image_round"] is None and gold_image in essential_graph:
            tracking["gold_image_round"] = rnd
        if tracking["same_entity_image_round"] is None:
            found = [n for n in other_entity_images if n in essential_graph]
            if found:
                tracking["same_entity_image_round"] = rnd
                tracking["same_entity_images_found"] = sorted(G.nodes[n]["source_id"] for n in found)

    CALLS.clear()
    t0 = time.time()
    error = tb = None
    log = {}  # filled in place by run_question, so it survives a crash
    try:
        ri.run_question(qa, G, chroma, on_graph=on_graph, log=log)
    except Exception as e:
        tb = traceback.format_exc()[-2000:]
        print(tb)
        error = crash_message(e, log)
    t_end = time.time()

    # status / stop round
    rounds = log.get("rounds", [])
    if error:
        status = "error"
    elif log.get("stopped_reason"):
        status = "context_too_large"
    elif rounds and rounds[-1].get("decision") == "Yes":
        status = "answered"
    else:
        status = "max_rounds"

    # images
    searches = log.get("A_searches", [])
    picked = [s["selected"] for s in searches if s.get("selected")]
    clip_top3 = [p for s in searches for p in s.get("clip_top3", [])]
    picked_nodes = [image_of_source[p] for p in picked]

    # per step / per round
    by_step = {}
    for c in CALLS:
        by_step.setdefault(c["step"], []).append(c)
    starts = tracking["round_start"]
    per_round = []
    for r in rounds:
        n = r["round"]
        calls = [c for c in CALLS if c["round"] == n]
        end = starts.get(n + 1, t_end)
        per_round.append({"round": n, "nodes": r["graph_before"]["nodes"], "edges": r["graph_before"]["edges"],
                          "decision": r.get("decision"), **summarise(calls),
                          "time_s": round(end - starts[n], 1) if n in starts else None})
    starting = summarise([c for c in CALLS if c["round"] == 0])
    starting["time_s"] = round(starts.get(1, t_end) - t0, 1)

    return {
        "question_id": qa["subgraph_id"],
        "model": sn.LLM_MODEL,
        "question": qa["question"],
        "golden_answer": qa["answer"],
        "answer": log.get("final_answer"),
        "status": status,
        "stop_round": len(rounds),
        "error": error or log.get("stopped_reason"),
        "traceback": tb,
        "end_to_end_time_s": round(t_end - t0, 1),
        **summarise(CALLS),
        "gold_image": gold_source,
        "picked_image": picked,
        "clip_top3": clip_top3,
        "gold_in_clip_top3": gold_source in clip_top3,
        "first_pick_correct": gold_source in picked,
        "first_pick_same_entity": any(n in other_entity_images for n in picked_nodes),
        "gold_image_in_graph_round": tracking["gold_image_round"],
        "same_entity_image_in_graph_round": tracking["same_entity_image_round"],
        "same_entity_images_found": tracking["same_entity_images_found"],
        "starting_nodes": starting,
        "rounds": per_round,
        "by_step": {s: summarise(c) for s, c in by_step.items()},
        "final_graph": log.get("essential_graph_size"),
    }, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="run at most this many questions")
    ap.add_argument("--model", default=sn.LLM_MODEL, help="LLM for every LLM / vision call")
    ap.add_argument("--questions", default=sn.QUESTIONS_FILE, help="questions .jsonl file (default: point questions)")
    ap.add_argument("--out-dir", default=None,
                    help="write <questions name>_answers.jsonl and <questions name>_logs/ here "
                         "(default: outputs/eval_results.jsonl and outputs/eval_logs/)")
    args = ap.parse_args()

    global RESULTS_FILE, LOGS_DIR
    sn.LLM_MODEL = args.model
    if args.out_dir:
        stem = os.path.splitext(os.path.basename(args.questions))[0]
        os.makedirs(args.out_dir, exist_ok=True)
        RESULTS_FILE = os.path.join(args.out_dir, f"{stem}_answers.jsonl")
        LOGS_DIR = os.path.join(args.out_dir, f"{stem}_logs")

    with open(args.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    done = set()
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, encoding="utf-8") as f:
            done = {json.loads(line)["question_id"] for line in f if line.strip()}
    todo = [q for q in questions if q["subgraph_id"] not in done][:args.limit]
    print(f"{len(questions)} questions, {len(done)} done, running {len(todo)}")

    G = nx.read_graphml(sn.GRAPH_FILE)
    chroma = chromadb.PersistentClient(path=sn.CHROMA_DIR)
    uri_to_node = {d["source_id"]: n for n, d in G.nodes(data=True) if d["type"] == "ENTITY"}
    image_of_source = {d["source_id"]: n for n, d in G.nodes(data=True) if d["type"] == "IMAGE"}
    # get_image_feature writes into G's image descriptions; restore them after every question
    original_image_desc = {n: G.nodes[n]["description"] for n in image_of_source.values()}

    langfuse = get_client()
    os.makedirs(LOGS_DIR, exist_ok=True)

    for i, qa in enumerate(todo, 1):
        qid = qa["subgraph_id"]
        print(f"\n===== [{i}/{len(todo)}] {qid} =====")
        with propagate_attributes(tags=["evaluation", "query_driven_graphrag", qid], trace_name=qid):
            with langfuse.start_as_current_observation(
                    as_type="generation", name="query_driven_graphrag", model=sn.LLM_MODEL,
                    input=qa["question"]) as gen:
                result, log = evaluate(qa, G, chroma, uri_to_node, image_of_source)
                gen.update(
                    output=result["answer"],
                    usage_details={"input": result["input_tokens"], "output": result["output_tokens"],
                                   "total": result["input_tokens"] + result["output_tokens"]},
                    cost_details=None if result["cost_usd"] is None else {
                        "input": result["input_tokens"] / 1e6 * PRICE_INPUT,
                        "output": result["output_tokens"] / 1e6 * PRICE_OUTPUT,
                        "total": result["cost_usd"]},
                    metadata={"end_to_end_time_s": result["end_to_end_time_s"], "status": result["status"],
                              "stop_round": result["stop_round"], "golden_answer": result["golden_answer"]},
                    level="ERROR" if result["status"] == "error" else "DEFAULT")
        langfuse.flush()

        for n, desc in original_image_desc.items():
            if G.nodes[n]["description"] != desc:
                G.nodes[n]["description"] = desc

        with open(RESULTS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        with open(os.path.join(LOGS_DIR, f"{qid}.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        print(f"-> {result['status']} (round {result['stop_round']}) | answer {result['answer']!r} | "
              f"gold {result['golden_answer']!r} | {result['input_tokens']}+{result['output_tokens']} tok | "
              f"${result['cost_usd']} | {result['end_to_end_time_s']}s")


if __name__ == "__main__":
    main()
