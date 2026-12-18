"""API keys and endpoints for FiF's LLM calls.

  gpt-*      -> OpenAI   (OPENAI_API_KEY)
  mistral-*  -> Mistral  (MISTRAL_API_KEY), through its OpenAI-compatible Chat Completions API

Keys are read from the environment, else from a .env file in this baseline's folder
(QA_baselines/FiF) or at the benchmark repository's root.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

FIF_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_ROOT = os.path.abspath(os.path.join(FIF_ROOT, "..", ".."))
ENV_FILES = (os.path.join(FIF_ROOT, ".env"), os.path.join(BENCH_ROOT, ".env"))

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"


def read_key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    for env_path in ENV_FILES:
        if os.path.exists(env_path):
            with open(env_path) as fh:
                for line in fh:
                    k, _, v = line.strip().partition("=")
                    if k.strip() == name:
                        return v.split("#", 1)[0].strip().strip('"').strip("'")
    raise RuntimeError(f"{name} not found in the environment or in {' / '.join(ENV_FILES)}")


def endpoint(model: str) -> Tuple[str, Optional[str]]:
    """(key, base_url) for a model name; base_url None = OpenAI's default."""
    if model.lower().startswith("mistral"):
        return read_key("MISTRAL_API_KEY"), MISTRAL_BASE_URL
    return read_key("OPENAI_API_KEY"), None


def cost_usd(rates: Optional[Dict[str, float]], input_tokens: int, output_tokens: int,
             cached_input_tokens: int = 0) -> float:
    """Cost from a pricing entry {input, cached_input, output} in USD per 1M tokens (0 if unknown)."""
    if not rates:
        return 0.0
    uncached = max(input_tokens - cached_input_tokens, 0)
    return (uncached * rates["input"] + cached_input_tokens * rates.get("cached_input", rates["input"])
            + output_tokens * rates["output"]) / 1_000_000


def pricing(model: str) -> Optional[Dict[str, float]]:
    """The model's entry in any config/model/mllm/*/_base.yaml pricing table (None if none has it)."""
    import glob
    import yaml
    for path in sorted(glob.glob(os.path.join(FIF_ROOT, "config", "model", "mllm", "*", "_base.yaml"))):
        with open(path) as fh:
            table = (yaml.safe_load(fh) or {}).get("pricing_usd_per_mtok") or {}
        if model in table:
            return table[model]
    return None
