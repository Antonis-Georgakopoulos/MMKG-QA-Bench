"""
Usage tracking for one pipeline run (one question), with optional Langfuse logging.

Records every LLM call the pipeline makes (via gpt_req.get_ans) and every Flock
SQL execution (from flock_get_metrics()), and keeps per-question totals:
input/output tokens, Flock API calls / images, and cost.

Langfuse: the runner logs one generation per question with the totals
(usage_and_cost, by_step). _log can also send each record as its own generation
under a parent span (set_parent), but the runner leaves the parent unset, so it's off.
"""

import os
import threading

# USD per 1M tokens, OpenAI Standard API rates.
PRICES = {
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
}

_lock = threading.Lock()
_state = {"parent": None, "records": []}
_langfuse = None


def langfuse():
    """The Langfuse client, or None when no keys are configured."""
    global _langfuse
    if _langfuse is None and os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        from langfuse import get_client
        _langfuse = get_client()
    return _langfuse


def reset():
    with _lock:
        _state["records"] = []
        _state["parent"] = None
        _state["picked"] = []


def set_parent(span):
    _state["parent"] = span


def set_picked(paths):
    """Image path(s) chosen by llm_first in the executed SQL."""
    _state["picked"] = list(paths)


def picked_image():
    """The picked image path, a list if several, or None if none was picked."""
    p = _state.get("picked") or []
    return p[0] if len(p) == 1 else (p or None)


def cost(model, input_tokens, output_tokens, cached_tokens=0):
    p = PRICES.get(model)
    if not p:
        return None
    return {
        "input": (input_tokens - cached_tokens) * p["input"] / 1e6 + cached_tokens * p["cached_input"] / 1e6,
        "output": output_tokens * p["output"] / 1e6,
    }


def _log(name, model, input, output, usage, cost_details, metadata):
    parent = _state["parent"]
    if parent is None or langfuse() is None:
        return
    gen = parent.start_observation(name=name, as_type="generation", model=model, input=input,
                                   output=output, usage_details=usage, cost_details=cost_details,
                                   metadata=metadata)
    gen.end()


def record_llm(step, model, prompt, output, usage):
    """One pipeline LLM call (OpenAI chat completion `usage` dict)."""
    usage = usage or {}
    inp, out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    c = cost(model, inp, out, cached)
    rec = {"kind": "llm", "step": step, "model": model, "input_tokens": inp, "output_tokens": out,
           "cached_tokens": cached, "cost": sum(c.values()) if c else None,
           "cost_input": c["input"] if c else 0, "cost_output": c["output"] if c else 0}
    with _lock:
        _state["records"].append(rec)
    _log(f"{step} LLM call", model, prompt, output, {"input": inp, "output": out},
         c, {"cached_tokens": cached})


def record_flock(metrics, model, sql):
    """One Flock SQL execution: metrics is the parsed flock_get_metrics() JSON."""
    for key, m in metrics.items():
        function = m.get("function") or key.rsplit("_", 1)[0]  # e.g. "llm_filter_1" -> llm_filter
        inp, out = m.get("input_tokens", 0), m.get("output_tokens", 0)
        c = cost(model, inp, out)
        rec = {"kind": "flock", "step": "align_correct", "function": function, "model": model,
               "input_tokens": inp, "output_tokens": out, "api_calls": m.get("api_calls", 0),
               "cost": sum(c.values()) if c else None,
               "cost_input": c["input"] if c else 0, "cost_output": c["output"] if c else 0}
        with _lock:
            _state["records"].append(rec)
        # max_batch_size is 1, so each API call carries one image
        _log(f"flock {key}", model, {"sql": sql}, None, {"input": inp, "output": out}, c,
             {"function": function, "api_calls": m.get("api_calls", 0),
              "images": m.get("api_calls", 0), "api_duration_ms": m.get("api_duration_ms")})


def totals():
    with _lock:
        recs = list(_state["records"])
    flock = [r for r in recs if r["kind"] == "flock"]
    t = {
        "input_tokens": sum(r["input_tokens"] for r in recs),
        "output_tokens": sum(r["output_tokens"] for r in recs),
        "pipeline_llm_calls": sum(1 for r in recs if r["kind"] == "llm"),
        "pipeline_input_tokens": sum(r["input_tokens"] for r in recs if r["kind"] == "llm"),
        "pipeline_output_tokens": sum(r["output_tokens"] for r in recs if r["kind"] == "llm"),
        "flock_input_tokens": sum(r["input_tokens"] for r in flock),
        "flock_output_tokens": sum(r["output_tokens"] for r in flock),
        "images_llm_filter": sum(r["api_calls"] for r in flock if r["function"] == "llm_filter"),
        "images_llm_first": sum(r["api_calls"] for r in flock if r["function"] == "llm_first"),
        "cost_usd": round(sum(r["cost"] or 0 for r in recs), 6),
    }
    t["images_total"] = t["images_llm_filter"] + t["images_llm_first"]
    return t


def usage_and_cost():
    """Totals in Langfuse's usage_details / cost_details format (one entry per question)."""
    with _lock:
        recs = list(_state["records"])
    inp, out = sum(r["input_tokens"] for r in recs), sum(r["output_tokens"] for r in recs)
    ci, co = sum(r["cost_input"] for r in recs), sum(r["cost_output"] for r in recs)
    return ({"input": inp, "output": out, "total": inp + out},
            {"input": round(ci, 6), "output": round(co, 6), "total": round(ci + co, 6)})


def by_step():
    """Tokens and cost per pipeline step; Flock's image calls get their own keys
    (flock_llm_filter, flock_llm_first) instead of counting under align_correct."""
    with _lock:
        recs = list(_state["records"])
    steps = {}
    for r in recs:
        key = f"flock_{r['function']}" if r["kind"] == "flock" else r["step"]
        s = steps.setdefault(key, {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        s["llm_calls"] += r.get("api_calls", 1)
        s["input_tokens"] += r["input_tokens"]
        s["output_tokens"] += r["output_tokens"]
        s["cost_usd"] = round(s["cost_usd"] + (r["cost"] or 0), 6)
    return steps
