"""
Per-question LLM call recording + Langfuse tracing for evaluation runs.

    recorder:  with call_recording() as calls:  ...   -> every LLM call made on this thread is appended
               to `calls` (step, tokens, cost, latency, error). The LLM client calls record_call().
    langfuse:  get_langfuse() returns a Langfuse client built from LANGFUSE_* in the environment or the
               repo's .env, or None when not configured / disabled (FIF_LANGFUSE=0).
               observation(...) is a context manager that is a no-op without Langfuse.

The step of a call is the FiF agent that made it (SubqueryPlanner, Orchestrator, ...), found from the
call stack, so no FiF code has to pass it.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional

from env import WORK_DIRECTORY

_local = threading.local()

# Classes whose frames are skipped when looking for the calling step.
_SKIP_CLASSES = {"GPT6Luna_Client", "ChatCompletions_Client", "ChatGPT5_Client", "BaseAgent"}


# ------------------------------------------------------------ call recording

@contextlib.contextmanager
def call_recording() -> Iterator[List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []
    prev = getattr(_local, "calls", None)
    _local.calls = calls
    try:
        yield calls
    finally:
        _local.calls = prev


def record_call(record: Dict[str, Any]) -> None:
    calls = getattr(_local, "calls", None)
    if calls is not None:
        calls.append(record)


def calling_step(max_depth: int = 25) -> str:
    """Name of the nearest FiF agent / generator object on the call stack."""
    frame = sys._getframe(1)
    for _ in range(max_depth):
        if frame is None:
            break
        obj = frame.f_locals.get("self")
        if obj is not None:
            name = type(obj).__name__
            if name not in _SKIP_CLASSES and "Client" not in name:
                return name
        frame = frame.f_back
    return "unknown"


# ------------------------------------------------------------ langfuse

_LANGFUSE = None
_LANGFUSE_READY = False
_LANGFUSE_LOCK = threading.Lock()


def _env_value(name: str) -> Optional[str]:
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.join(WORK_DIRECTORY, ".env")
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                k, _, v = line.strip().partition("=")
                if k == name:
                    return v.strip().strip('"').strip("'") or None
    return None


def get_langfuse():
    global _LANGFUSE, _LANGFUSE_READY
    if _LANGFUSE_READY:
        return _LANGFUSE
    with _LANGFUSE_LOCK:
        if _LANGFUSE_READY:
            return _LANGFUSE
        _LANGFUSE_READY = True
        if os.environ.get("FIF_LANGFUSE", "1") == "0":
            return None
        pk, sk = _env_value("LANGFUSE_PUBLIC_KEY"), _env_value("LANGFUSE_SECRET_KEY")
        url = _env_value("LANGFUSE_BASE_URL") or _env_value("LANGFUSE_HOST")
        if not (pk and sk):
            return None
        try:
            from langfuse import Langfuse
            _LANGFUSE = Langfuse(public_key=pk, secret_key=sk, base_url=url)
        except Exception as exc:
            print(f"[langfuse] disabled: {type(exc).__name__}: {exc}")
            _LANGFUSE = None
        return _LANGFUSE


@contextlib.contextmanager
def observation(**kwargs):
    """Langfuse start_as_current_observation, or a no-op yielding None."""
    lf = get_langfuse()
    if lf is None:
        yield None
        return
    with lf.start_as_current_observation(**kwargs) as obs:
        yield obs


@contextlib.contextmanager
def trace_attributes(**kwargs):
    lf = get_langfuse()
    if lf is None:
        yield
        return
    from langfuse import propagate_attributes
    with propagate_attributes(**kwargs):
        yield


def flush_langfuse() -> None:
    lf = get_langfuse()
    if lf is not None:
        try:
            lf.flush()
        except Exception as exc:
            print(f"[langfuse] flush failed: {exc}")
