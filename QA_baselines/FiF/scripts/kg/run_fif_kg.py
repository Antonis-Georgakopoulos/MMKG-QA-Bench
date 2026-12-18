"""
End-to-end FiF run on a KG question set (DB15K, FB15K-237, ...; point_questions.jsonl, filtering_questions.jsonl, ...):
retrieval (FiF retriever, unchanged) followed by the answer step (FiF's LILaC generator, unchanged:
top-10 components, concise f_answers() prompt).

Question sets are read from the graph's own questions_dir (config/dataset/<dataset>/_base.yaml);
--questions-file takes a file name in that folder (or an explicit path).

Outputs are kept apart per graph and per question set (<set> = the questions file name without .jsonl):
    <results>/fif/<dataset>/eval/<set>/<run-name>/                  results.jsonl, summary.json, config.json
    <results>/fif/<dataset>/retrieval/<set>_<run-name>_retrieval/   FiF retrieval output + per-question traces

Answer scoring (correct / lenient_correct) is only done for single-string gold answers (point questions);
other question sets just get the answers and retrieval traces.

One JSON object per question in <out>/results.jsonl (resumable: questions with status "success" are
skipped on rerun; errored ones are retried). <out>/summary.json has the totals.

Every LLM call is recorded (step, input/output/reasoning tokens, proxy-reported cost, latency, error)
and traced to Langfuse (tags: fif, <set>, <question id>, inference_evaluation) when LANGFUSE_*
keys are set in .env.

Needs the FiF indexer server for the dataset running (port = indexer_port in its config: db15k 9010, fb15k237 9011):
    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. OMDR_MOUNT=$PWD/data/fif_mount python src/algorithm/fif/data_structure/indexer/server.py \
        --target_dataset fb15k237 --embedding_model jinaclipv2 --index_gpu_num -1

Example:
    PYTHONPATH=. OMDR_MOUNT=$PWD/data/fif_mount python scripts/kg/run_fif_kg.py --dataset db15k --run-name db15k_fif_v1 --max-cost 10
    PYTHONPATH=. OMDR_MOUNT=$PWD/data/fif_mount python scripts/kg/run_fif_kg.py --dataset fb15k237 --questions-file filtering_questions.jsonl \
        --run-name fb15k237_fif_v1 --max-cost 2 --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from argparse import Namespace
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

# config only (no env.py import: OMDR_MOUNT is defaulted in main() before FiF modules are imported)
from src.algorithm.fif.data_structure.kg_graph.config import (  # noqa: E402
    QUESTIONS_FILE_ENV, kg_config, kg_datasets, resolve_questions_file,
)

CID_RE = re.compile(r"^(root|[a-z]_\d+(?:_\d+)*)$")
DESCRIPTION = "FiF (Failure is Feedback) inference on {print_name} {question_set}"


# ============================================================ scoring

def _norm(s: Any) -> str:
    s = str(s).replace("_", " ").lower().strip()
    s = re.sub(r"[^\w\s.\-:/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(".").strip()


def _flatten(ans: Any) -> List[str]:
    if ans is None:
        return []
    if isinstance(ans, (list, tuple)):
        out = []
        for a in ans:
            out.extend(_flatten(a))
        return out
    if isinstance(ans, dict):
        return _flatten(list(ans.values()))
    s = str(ans).strip()
    return [s] if s else []


def _as_float(s: str) -> Optional[float]:
    try:
        v = float(str(s).replace(",", "").strip())
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _as_date(s: str):
    from dateutil import parser as dparser
    try:
        return dparser.parse(str(s), fuzzy=False).date()
    except Exception:
        return None


def score_answer(pred: Any, gold: str) -> Dict[str, Any]:
    preds = _flatten(pred)
    g = _norm(gold)
    exact = any(_norm(p) == g for p in preds)
    numeric = False
    gf = _as_float(gold)
    if gf is not None:
        for p in preds:
            pf = _as_float(p)
            if pf is not None and abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)):
                numeric = True
    date = False
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(gold).strip()):
        gd = _as_date(gold)
        date = gd is not None and any(_as_date(p) == gd for p in preds)
    contains = any(g and (g in _norm(p) or (len(_norm(p)) >= 3 and _norm(p) in g)) for p in preds)
    correct = exact or numeric or date
    return {"exact_match": exact, "numeric_match": numeric, "date_match": date,
            "contains_match": contains, "correct": correct, "lenient_correct": correct or contains}


# ============================================================ gold chain helpers

def gold_info(raw: Dict[str, Any], to_entity) -> Dict[str, Any]:
    """to_entity: the graph source's question_entity (question entity reference -> docname or None)."""
    sub = raw.get("supporting_subgraph") or {}
    images = [i.split("image:", 1)[-1] for i in raw.get("image_ids_used", [])]
    image_entities = [n for n in (to_entity(e.get("subject")) for e in sub.get("image_edges", [])) if n is not None]
    chain_entities: List[str] = []
    for e in image_entities:
        if e not in chain_entities:
            chain_entities.append(e)
    for e in sub.get("factual_edges", []):
        for token in (e.get("subject"), e.get("object")):
            name = to_entity(token)
            if name is not None and name not in chain_entities:
                chain_entities.append(name)
    return {"gold_images": images, "gold_image_entities": image_entities, "chain_entities": chain_entities}


def collect_nids(obj: Any, out: List[Tuple[str, str]]) -> None:
    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and all(isinstance(x, str) for x in obj) and CID_RE.match(obj[1]):
            out.append((obj[0], obj[1]))
            return
        for x in obj:
            collect_nids(x, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_nids(v, out)


def collect_docs(obj: Any, out: Set[str]) -> None:
    """Entity names in candidate_documents lists ([doc, score] pairs)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "candidate_documents" and isinstance(v, list):
                for item in v:
                    if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
                        out.add(item[0])
            else:
                collect_docs(v, out)
    elif isinstance(obj, list):
        for x in obj:
            collect_docs(x, out)


def sum_api_usage(obj: Any) -> Dict[str, float]:
    tot = {"input_tokens": 0, "output_tokens": 0, "cost_usd_estimated": 0.0}
    def walk(o):
        if isinstance(o, dict):
            u = o.get("api_usage")
            if isinstance(u, dict):
                tot["input_tokens"] += int(u.get("input_tokens", 0) or 0)
                tot["output_tokens"] += int(u.get("output_tokens", 0) or 0)
                tot["cost_usd_estimated"] += float(u.get("estimated_cost_usd", 0.0) or 0.0)
            for k, v in o.items():
                if k != "api_usage":
                    walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(obj)
    return tot


# ============================================================ worker

_W: Dict[str, Any] = {}


def init_worker(cfg: Dict[str, Any]) -> None:
    # A failing initializer makes multiprocessing restart workers forever: keep the error instead,
    # and every task then returns it (the main process stops on it).
    try:
        ident = (mp.current_process()._identity or (1,))[0]
        time.sleep(4 * ((ident - 1) % 8))     # stagger: each FiF retriever writes the run's config.yaml at start
        _init_worker(cfg)
    except Exception:
        _W["init_error"] = traceback.format_exc()


def _init_worker(cfg: Dict[str, Any]) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from src.algorithm.fif.failure_is_feedback.fif_retriever import ProStraRetriever
    from src.algorithm.fif.generator.lilac_generator import LilacGenerator
    from src.algorithm.fif.data_structure.kg_graph.components import EntityImage, EntitySubImage
    from src.algorithm.fif.data_structure.kg_graph.sources import get_source

    args = Namespace(
        run_name=cfg["retrieval_run_name"], target_dataset=cfg["dataset"], sample_seed=None, sample_num=None,
        overwrite="append", target_qids=None, num_workers=1,
        top_k_edges=None, beam_width=None, num_iterations=cfg["num_iterations"], hop_mode=None,
        reasoning_model=cfg["llm"], reasoning_effort=cfg["reasoning_effort"],
        component_char_limit=cfg["component_char_limit"], embedding_model=cfg["embedder"], embedding_gpu_num=None,
    )
    retriever = ProStraRetriever(args=args)
    generator = LilacGenerator(args=None, is_worker=True, cfg_override={
        "run_name": cfg["run_name"], "mode": "online", "target_dataset": cfg["dataset"],
        "mllm_model": cfg["llm"], "top_k_components": cfg["top_k_components"], "verbosity_mode": "concise",
        "overwrite": "append",
    })
    graph = retriever._lcg
    if getattr(graph, "source_name", None) != cfg["kg_source"]:
        raise RuntimeError(f"retriever loaded graph {getattr(graph, 'source_name', None)!r}, expected {cfg['kg_source']!r}")

    # gold-image lookup: "<image folder>/google_n.jpg" -> (entity, i_k); entity -> its image cids
    image_nid: Dict[str, Tuple[str, str]] = {}
    entity_images: Dict[str, List[str]] = defaultdict(list)
    for doc_name, doc in graph._docname_to_document.items():
        for cid, node in doc.get_cid_to_component().items():
            comp = node.get_component()
            if isinstance(comp, EntityImage) and not isinstance(comp, EntitySubImage):
                key = "/".join(comp.image_path.split(os.sep)[-2:])
                image_nid[key] = (doc_name, cid)
                entity_images[doc_name].append(cid)

    _W.update(cfg=cfg, retriever=retriever, generator=generator, graph=graph,
              image_nid=image_nid, entity_images=entity_images,
              to_entity=get_source(cfg["kg_source"]).question_entity)


def _image_of(nid: Tuple[str, str]) -> Optional[Tuple[str, str]]:
    """Image nid an image/crop nid belongs to (i_k or i_k_n -> i_k)."""
    doc, cid = nid
    if not cid.startswith("i_"):
        return None
    return (doc, "_".join(cid.split("_")[:2]))


def _image_path(nid: Tuple[str, str]) -> Optional[str]:
    try:
        comp = _W["graph"].get_node_by_nid(nid[0], nid[1]).get_component()
        return "/".join(comp.image_path.split(os.sep)[-2:])
    except Exception:
        return None


def run_question(task: Dict[str, Any]) -> Dict[str, Any]:
    from src.utils.llm_tracking import call_recording, observation, trace_attributes, flush_langfuse
    from src.model.mllm.mllms.gpt6_luna_uva.client import BudgetExceeded

    cfg, raw, qidx = _W["cfg"], task["raw"], task["qidx"]
    qid = raw["qa_id"]
    retriever, generator = _W["retriever"], _W["generator"]
    gi = gold_info(raw, _W["to_entity"])
    gold_nids = [_W["image_nid"].get(p) for p in gi["gold_images"]]
    gold_nids = [n for n in gold_nids if n]

    rec: Dict[str, Any] = {
        "question_id": raw.get("subgraph_id", qid), "qa_id": qid, "model": cfg["llm_variant"],
        "pipeline": "fif",
        "question": raw["question"], "golden_answer": raw["answer"],
        "answer": None, "raw_generation": None, "status": "success", "error": None, "error_stage": None,
        "traceback": None,
    }
    # point-question fields (only used for the summary breakdowns); other question sets do not have them
    for key, out_key in (("answer_type", "answer_type"), ("num_hops", "num_hops"), ("chain", "gold_chain")):
        if key in raw:
            rec[out_key] = raw[key]
    t_start = time.time()
    t_retr = t_gen = 0.0
    details = None
    gen_result = None
    question_obj = retriever._questions_manager.get_question_instance_by_qid(qid)

    tags = ["fif", cfg["question_set"], qid, "inference_evaluation",
            f"reasoning_{cfg['reasoning_effort']}", cfg["run_name"]]
    with call_recording() as calls, trace_attributes(
        tags=tags, session_id=cfg["run_name"], trace_name=f"fif {qid}",
        metadata={"description": DESCRIPTION.format(**cfg), "question_id": qid, "run_name": cfg["run_name"],
                  "dataset": f"{cfg['print_name']} {cfg['question_set']}", "model": cfg["llm_variant"],
                  "reasoning_effort": cfg["reasoning_effort"]},
    ), observation(name="fif_question", as_type="agent",
                   input={"question": raw["question"], "question_id": qid},
                   metadata={"description": DESCRIPTION.format(**cfg), "golden_answer": raw["answer"], "chain": raw.get("chain")}) as root:
        stage = "retrieval"
        try:
            with observation(name="fif_retrieval", as_type="retriever", input={"question": raw["question"]}) as span:
                t0 = time.time()
                retriever.retrieve(qidx, question_obj)
                t_retr = time.time() - t0
                with open(os.path.join(retriever._details_dir, f"{qidx}.json"), encoding="utf-8") as fh:
                    details = json.load(fh)
                if span is not None:
                    span.update(output={"retrieved": details.get("retrieved_nids", [])[:cfg["top_k_components"]]})

            stage = "generation"
            components = [(n[0][0], n[0][1], n[1]) for n in details.get("retrieved_nids", [])]
            if not components:
                raise RuntimeError("FiF retrieved no components, so the answer step has nothing to answer from")
            with observation(name="fif_generation", as_type="chain", input={"question": raw["question"]}) as span:
                t0 = time.time()
                gen_result = generator.generate_online(qid, question_obj, components, write_output=False)
                t_gen = time.time() - t0
                if gen_result is None:
                    raise RuntimeError("FiF generator returned no result (prompt could not be built)")
                rec["answer"] = gen_result.get("predicted_answer")
                rec["raw_generation"] = gen_result.get("original_generation_result")
                if span is not None:
                    span.update(output={"answer": rec["answer"], "raw": rec["raw_generation"]})
        except BudgetExceeded as exc:
            rec.update(status="budget_stopped", error=str(exc), error_stage=stage, traceback=traceback.format_exc())
        except Exception as exc:
            rec.update(status="error", error=f"{stage}: {type(exc).__name__}: {exc}", error_stage=stage,
                       traceback=traceback.format_exc())

        rec["end_to_end_time_s"] = round(time.time() - t_start, 2)
        rec["retrieval_time_s"] = round(t_retr, 2)
        rec["generation_time_s"] = round(t_gen, 2)

        # ---- LLM usage (exact, per call)
        by_step: Dict[str, Dict[str, Any]] = {}
        for c in calls:
            s = by_step.setdefault(c["step"], {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                "reasoning_tokens": 0, "cost_usd": 0.0, "time_s": 0.0, "errors": 0})
            s["llm_calls"] += 1
            for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
                s[k] += c[k]
            s["cost_usd"] = round(s["cost_usd"] + c["cost_usd"], 6)
            s["time_s"] = round(s["time_s"] + c["time_s"], 2)
            s["errors"] += 1 if c["error"] else 0
        rec["llm_calls"] = len(calls)
        rec["input_tokens"] = sum(c["input_tokens"] for c in calls)
        rec["output_tokens"] = sum(c["output_tokens"] for c in calls)
        rec["reasoning_tokens"] = sum(c["reasoning_tokens"] for c in calls)
        rec["cost_usd"] = round(sum(c["cost_usd"] for c in calls), 6)
        rec["llm_call_errors"] = [{"step": c["step"], "error": c["error"], "attempts": c["attempts"]} for c in calls if c["error"]]
        rec["by_step"] = by_step
        rec["images_sent_to_llm"] = sum(c["n_images"] for c in calls)

        # ---- retrieval trace and image metrics
        rec.update(_retrieval_metrics(details, gi, gold_nids))

        # ---- answer scoring (single-string gold answers only)
        if not isinstance(raw["answer"], str):
            pass
        elif rec["status"] == "success":
            rec.update(score_answer(rec["answer"], raw["answer"]))
        else:
            rec.update({"exact_match": False, "numeric_match": False, "date_match": False,
                        "contains_match": False, "correct": False, "lenient_correct": False})

        if root is not None:
            root.update(
                output={"answer": rec["answer"], "golden_answer": raw["answer"], "correct": rec.get("correct"),
                        "status": rec["status"], "error": rec["error"]},
                level="ERROR" if rec["status"] != "success" else "DEFAULT",
                metadata={"llm_calls": rec["llm_calls"], "input_tokens": rec["input_tokens"],
                          "output_tokens": rec["output_tokens"], "cost_usd": rec["cost_usd"],
                          "gold_image_retrieved_any_step": rec.get("gold_image_retrieved_any_step"),
                          "gold_image_in_answer_context": rec.get("gold_image_in_answer_context")},
            )
    flush_langfuse()
    return rec


def _retrieval_metrics(details: Optional[Dict[str, Any]], gi: Dict[str, Any], gold_nids: List[Tuple[str, str]]) -> Dict[str, Any]:
    cfg = _W["cfg"]
    out: Dict[str, Any] = {
        "gold_image": gi["gold_images"][0] if len(gi["gold_images"]) == 1 else gi["gold_images"],
        "gold_image_node": [list(n) for n in gold_nids],
        "gold_image_entity": gi["gold_image_entities"][0] if len(gi["gold_image_entities"]) == 1 else gi["gold_image_entities"],
    }
    gold_set = set(gold_nids)
    gold_ents = set(gi["gold_image_entities"])
    if details is None:
        out.update({"subtasks": None, "rounds": [], "num_rounds": 0})
        return out

    steps = (details.get("memory") or {}).get("tool_usage") or []

    # first search: FiF's full_component_search top 30 (memory step 0)
    first_nids: List[Tuple[str, str]] = []
    if steps:
        sel = (((steps[0].get("retrieval_result") or {}).get("component_result") or {}).get("selected_components")) or []
        collect_nids(sel, first_nids)
    first_imgs = [n for n in first_nids if n[1].startswith("i_")]
    out["first_search_top3"] = [list(n) for n in first_nids[:3]]
    out["first_search_top3_images"] = [_image_path(_image_of(n)) for n in first_imgs[:3]]
    ranks = [i + 1 for i, n in enumerate(first_nids) if _image_of(n) in gold_set]
    out["gold_image_first_search_rank"] = ranks[0] if ranks else None
    out["gold_in_first_search_top3"] = bool(ranks and ranks[0] <= 3)
    first_img = _image_of(first_imgs[0]) if first_imgs else None
    out["first_image_pick"] = _image_path(first_img) if first_img else None
    out["first_pick_correct"] = first_img in gold_set if first_img else False
    out["first_pick_same_entity"] = bool(first_img and first_img[0] in gold_ents)

    # every step
    rounds = []
    seen_round: Optional[int] = None
    same_entity_round: Optional[int] = None
    same_entity_images: Set[str] = set()
    entities_seen: Set[str] = set()
    for i, st in enumerate(steps):
        nids: List[Tuple[str, str]] = []
        collect_nids(st, nids)
        docs: Set[str] = set()
        collect_docs(st, docs)
        entities_seen |= {n[0] for n in nids} | docs
        imgs = {_image_of(n) for n in nids if n[1].startswith("i_")}
        if seen_round is None and imgs & gold_set:
            seen_round = i
        same = {im for im in imgs if im and im[0] in gold_ents}
        if same and same_entity_round is None:
            same_entity_round = i
        same_entity_images |= {_image_path(im) for im in same if im}
        decisions = st.get("action_decisions") or []
        d0 = decisions[0] if decisions else {}
        rr = st.get("retrieval_result") or {}
        cr = rr.get("component_result") or {}
        cand = (rr.get("candidate_result") or {}).get("candidate_documents") or []
        usage = sum_api_usage(st)
        # steps without an orchestrator decision: the first search (step 0) and FiF's final rerank
        action = d0.get("next_action") or ("initial_search" if i == 0 else "rerank")
        rounds.append({
            "round": i, "action": action, "subtask": rr.get("subquery_task") or d0.get("retrieval_task"),
            "document_search_mode": d0.get("document_search_mode") or (rr.get("candidate_result") or {}).get("mode"),
            "component_search_mode": d0.get("component_search_mode") or cr.get("mode"),
            "status": rr.get("final_status"), "candidate_documents": len(cand),
            "selected_components": len(cr.get("selected_components") or []),
            "gold_image_seen": bool(imgs & gold_set), "same_entity_image_seen": bool(same),
            "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
            "cost_usd_estimated": round(usage["cost_usd_estimated"], 6),
        })
    out["rounds"] = rounds
    out["num_rounds"] = len(rounds)
    out["stop_round"] = len(rounds) - 1 if rounds else None
    out["actions"] = [r["action"] for r in rounds]
    out["subtasks"] = details.get("retrieval_tasks")
    out["gold_image_retrieved_any_step"] = seen_round is not None
    out["gold_image_in_graph_round"] = seen_round
    out["same_entity_image_in_graph_round"] = same_entity_round
    out["same_entity_images_found"] = sorted(p for p in same_entity_images if p)

    # final retrieval and what the answer step saw (FiF generator: first top_k unique components)
    final = [(n[0][0], n[0][1]) for n in details.get("retrieved_nids", [])]
    out["num_retrieved"] = len(final)
    franks = [i + 1 for i, n in enumerate(final) if _image_of(n) in gold_set]
    out["gold_image_final_rank"] = franks[0] if franks else None
    ctx: List[Tuple[str, str]] = []
    for n in final:
        if n not in ctx:
            ctx.append(n)
        if len(ctx) >= cfg["top_k_components"]:
            break
    out["answer_context"] = [list(n) for n in ctx]
    ctx_imgs = [_image_of(n) for n in ctx if n[1].startswith("i_")]
    out["picked_image"] = [p for p in (_image_path(im) for im in ctx_imgs) if p]
    out["gold_image_in_answer_context"] = any(im in gold_set for im in ctx_imgs)
    out["chain_entities"] = gi["chain_entities"]
    out["chain_entities_reached"] = [e for e in gi["chain_entities"] if e in entities_seen]
    out["chain_entities_in_answer_context"] = [e for e in gi["chain_entities"] if any(n[0] == e for n in ctx)]
    texts = []
    for n in ctx:
        try:
            texts.append(_W["graph"].get_node_by_nid(n[0], n[1]).get_component().serialize_into_prompt(1)[0] or "")
        except Exception:
            pass
    out["_context_text_norm"] = _norm(" ".join(texts))
    return out


def run_task(task: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if _W.get("init_error"):
            raise RuntimeError("worker setup failed:\n" + _W["init_error"])
        rec = run_question(task)
    except Exception as exc:     # anything outside the per-stage handlers
        raw = task["raw"]
        rec = {"question_id": raw.get("subgraph_id", raw["qa_id"]), "qa_id": raw["qa_id"], "model": (_W.get("cfg") or {}).get("llm_variant"),
               "pipeline": "fif", "question": raw["question"], "golden_answer": raw["answer"], "answer": None,
               "status": "error", "error": f"runner: {type(exc).__name__}: {exc}", "error_stage": "runner",
               "traceback": traceback.format_exc()}
        if isinstance(raw["answer"], str):
            rec.update(correct=False, lenient_correct=False)
    ctx_text = rec.pop("_context_text_norm", "")
    if isinstance(task["raw"]["answer"], str):
        g = _norm(task["raw"]["answer"])
        rec["answer_in_context"] = bool(g and g in ctx_text)
    return rec


# ============================================================ main

def _key_spend(variant: str = "gpt-6-luna") -> Optional[float]:
    """Current proxy spend of the UvA key, from one tiny call to the run's own model."""
    import openai
    from src.model.mllm.mllms.gpt6_luna_uva.client import _read_env_key
    c = openai.OpenAI(api_key=_read_env_key("UvA_API_KEY"), base_url="https://llmproxy.uva.nl", max_retries=2)
    if variant.lower().startswith(("qwen", "mistral")):   # Chat Completions only
        raw = c.chat.completions.with_raw_response.create(
            model=variant, messages=[{"role": "user", "content": "Reply with ok"}])
    else:
        raw = c.responses.with_raw_response.create(model=variant, input="Reply with ok", reasoning={"effort": "low"})
    s = raw.headers.get("x-litellm-key-spend")
    return float(s) if s else None


def _summary(path: str) -> Dict[str, Any]:
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    latest = {}
    for r in recs:
        latest[r["qa_id"]] = r
    rs = list(latest.values())
    ok = [r for r in rs if r.get("status") == "success"]
    scored = any("correct" in r for r in rs)
    def rate(key, pool):
        return round(sum(bool(r.get(key)) for r in pool) / len(pool), 4) if pool else None
    out = {
        "questions": len(rs), "success": len(ok), "errors": sum(r.get("status") == "error" for r in rs),
        "budget_stopped": sum(r.get("status") == "budget_stopped" for r in rs),
        "accuracy_strict": rate("correct", rs), "accuracy_lenient": rate("lenient_correct", rs),
        "accuracy_strict_on_success": rate("correct", ok),
        "gold_image_in_first_search_top3": rate("gold_in_first_search_top3", rs),
        "gold_image_retrieved_any_step": rate("gold_image_retrieved_any_step", rs),
        "gold_image_in_answer_context": rate("gold_image_in_answer_context", rs),
        "answer_in_context": rate("answer_in_context", rs),
        "llm_calls": sum(r.get("llm_calls", 0) for r in rs),
        "input_tokens": sum(r.get("input_tokens", 0) for r in rs),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rs),
        "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in rs),
        "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rs), 4),
        "mean_end_to_end_time_s": round(sum(r.get("end_to_end_time_s", 0) for r in rs) / len(rs), 2) if rs else None,
    }
    if not scored:   # no single-string gold answers in this question set
        for k in ("accuracy_strict", "accuracy_lenient", "accuracy_strict_on_success", "answer_in_context"):
            out.pop(k)
        return out
    for key in ("answer_type", "num_hops"):
        if not any(key in r for r in rs):
            continue
        groups = defaultdict(list)
        for r in rs:
            groups[str(r.get(key))].append(r)
        out[f"accuracy_strict_by_{key}"] = {k: {"n": len(v), "acc": rate("correct", v)} for k, v in sorted(groups.items())}
    return out


# --llm choices: MLLM registry name -> model name on the UvA proxy
LLM_VARIANTS = {"gpt6_luna_uva": "gpt-6-luna", "qwen3_6_uva": "Qwen3.6", "qwen3_5_uva": "Qwen3.5",
                "qwen3_5_9b_ollama": "qwen3.5-9b-fif", "mistral_large_4_uva": "mistral-large-4-latest",
                "mistral_small_3_2_uva": "mistral-small-3.2", "qwen2_5_vl_uva": "Qwen-2.5-VL"}
LOCAL_LLMS = {"qwen3_5_9b_ollama"}    # run on this machine (Ollama): no UvA key spend to check


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=kg_datasets())
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--questions-file", default=None,
                    help="file name in the dataset's questions_dir (default: questions_file of its config), or a path; "
                         "its name without .jsonl names the output folder")
    ap.add_argument("--llm", default="gpt6_luna_uva", choices=list(LLM_VARIANTS),
                    help="model for every FiF LLM call (retrieval agents and answer step), via the UvA proxy")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-cost", type=float, required=True, help="stop once the UvA key spends this much more (USD)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qids", nargs="*", default=None, help="only these qa_ids")
    ap.add_argument("--num-iterations", type=int, default=8)
    ap.add_argument("--reasoning-effort", default="low", help="FiF agents (paper: low)")
    ap.add_argument("--component-char-limit", type=int, default=2048)
    ap.add_argument("--top-k-components", type=int, default=10)
    args = ap.parse_args()

    if not os.environ.get("OMDR_MOUNT"):
        os.environ["OMDR_MOUNT"] = os.path.join(REPO_ROOT, "data", "fif_mount")
    os.environ.setdefault("PYTHONPATH", REPO_ROOT)

    DATASET = args.dataset
    kg_cfg = kg_config(DATASET)
    questions_file = resolve_questions_file(kg_cfg, args.questions_file)
    if not os.path.exists(questions_file):
        raise SystemExit(f"questions file not found: {questions_file}")
    question_set = os.path.splitext(os.path.basename(questions_file))[0]
    os.environ[QUESTIONS_FILE_ENV] = questions_file   # read by the KG dataset, here and in the workers
    port = int(kg_cfg["indexer_port"])

    from src.dataset.registry import DATASET_REGISTRY
    import src.utils.directory as DirUtils
    import requests

    try:
        requests.get(f"http://127.0.0.1:{port}/health", timeout=5).raise_for_status()
    except Exception as exc:
        raise SystemExit(f"FiF indexer server for {DATASET} is not reachable on :{port} ({exc}); start it first.")

    ds = DATASET_REGISTRY[DATASET]()
    ds.initiate_dataset()
    qids = ds.get_qid_list()
    if args.qids:
        qids = [q for q in qids if q in set(args.qids)]

    out_dir = os.path.join(DirUtils.mnt_algorithm_results_dir(), "fif", DATASET, "eval", question_set, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "results.jsonl")
    done: Set[str] = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            # a question where an LLM call failed for good (e.g. the answer step got only 502s) is redone
            if r.get("status") == "success" and not r.get("llm_call_errors"):
                done.add(r["qa_id"])
            else:
                done.discard(r["qa_id"])
    order = {q: i + 1 for i, q in enumerate(ds.get_qid_list())}
    todo = [q for q in qids if q not in done]
    if args.limit:
        todo = todo[: args.limit]

    llm_variant = LLM_VARIANTS[args.llm]
    spend0 = None
    for attempt in range(0 if args.llm in LOCAL_LLMS else 6):   # the self-hosted models return short bursts of 502 Bad Gateway
        try:
            spend0 = _key_spend(llm_variant)
            break
        except Exception as exc:
            if attempt == 5:
                raise
            print(f"[run] key spend check failed ({type(exc).__name__}), retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    cap = (spend0 or 0.0) + args.max_cost
    os.environ["FIF_MAX_KEY_SPEND"] = f"{cap:.4f}"
    print(f"[run] {len(qids)} questions, {len(done)} already done, {len(todo)} to do | workers={args.workers} | "
          f"llm={llm_variant} | key spend {'n/a (local)' if spend0 is None else f'${spend0:.2f}'}, stop at ${cap:.2f} | out={out_path}", flush=True)
    if not todo:
        print(json.dumps(_summary(out_path), indent=1))
        return

    cfg = {"dataset": DATASET, "kg_source": kg_cfg["kg_source"], "print_name": kg_cfg["print_name"],
           "run_name": args.run_name, "question_set": question_set, "questions_file": questions_file,
           "retrieval_run_name": f"{question_set}_{args.run_name}_retrieval",
           "llm": args.llm, "llm_variant": llm_variant, "embedder": "jinaclipv2", "reasoning_effort": args.reasoning_effort,
           "num_iterations": args.num_iterations, "component_char_limit": args.component_char_limit,
           "top_k_components": args.top_k_components}
    json.dump({**cfg, "max_cost": args.max_cost, "key_spend_at_start": spend0, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(out_dir, "config.json"), "w"), indent=1)

    # FiF's retriever creates its output folders with a check-then-mkdir; create them here once so
    # parallel workers do not race on it.
    retr_dir = os.path.join(DirUtils.mnt_algorithm_results_dir(), "fif", DATASET, "retrieval", cfg["retrieval_run_name"])
    os.makedirs(os.path.join(retr_dir, "details"), exist_ok=True)

    tasks = [{"qidx": order[q], "raw": ds.get_raw_question(q)} for q in todo]
    t0 = time.time()
    n = n_ok = n_correct = 0
    cost = 0.0
    stopped = False
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=init_worker, initargs=(cfg,)) as pool, \
            open(out_path, "a", encoding="utf-8") as fh:
        for rec in pool.imap_unordered(run_task, tasks, chunksize=1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            n_ok += rec.get("status") == "success"
            n_correct += bool(rec.get("correct"))
            cost += rec.get("cost_usd", 0.0) or 0.0
            print(f"[run] {n}/{len(tasks)} {rec['qa_id']} {rec['status']:<14} correct={rec.get('correct', '-')!s:<5} "
                  f"answer={str(rec.get('answer'))[:40]!r} gold={rec['golden_answer']!r} | ok {n_ok} correct {n_correct} | "
                  f"${cost:.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)
            if rec.get("error_stage") == "runner" and "worker setup failed" in str(rec.get("error")):
                print("[run] worker setup failed, stopping:\n" + rec["traceback"], flush=True)
                pool.terminate()
                break
            if rec.get("status") == "budget_stopped" and not stopped:
                print("[run] spending cap reached: stopping.", flush=True)
                stopped = True
                pool.terminate()
                break

    summary = _summary(out_path)
    summary["llm"] = llm_variant
    summary["run_time_min_this_session"] = round((time.time() - t0) / 60, 1)
    summary["questions_this_session"] = n
    try:
        if args.llm in LOCAL_LLMS:
            raise RuntimeError("local model")
        spend1 = _key_spend(llm_variant)
        summary["key_spend_start_end"] = [spend0, spend1]
    except Exception:
        pass
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
