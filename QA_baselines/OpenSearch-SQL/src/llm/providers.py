"""
Which API a model name is sent to. Used by the pipeline (llm/model.py), by Flock's
image calls (runner/duckdb_flock.py), by the preprocessing scripts and by the example
run_query.py scripts, so they all pick the same provider and key.

  gpt-*, o*-* ...  -> OpenAI   (OPENAI_API_KEY)
  mistral-*        -> Mistral  (MISTRAL_API_KEY), through its OpenAI-compatible API

Both providers speak the OpenAI Chat Completions API, so the pipeline uses the openai
client and Flock uses an OPENAI secret for both; only the key and base URL differ.
Keys are read from the environment, or from a .env file in this baseline's folder or
at the benchmark repository's root.
"""

import os
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[2]  # QA_baselines/OpenSearch-SQL
BENCH_REPO = BASELINE.parent.parent             # MMKG-QA-Bench

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
# Names we use in result files -> the provider's API model name
API_MODEL = {"mistral-small-3.2": "mistral-small-2506"}


def load_env():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for env in (BASELINE / ".env", BENCH_REPO / ".env"):  # earlier files win
        load_dotenv(env)


def provider(model):
    """(api_key, base_url, api_model) for a model name; base_url None = OpenAI's default."""
    load_env()
    api_model = API_MODEL.get(model, model)
    if model.startswith("mistral"):
        key_name, base_url = "MISTRAL_API_KEY", MISTRAL_BASE_URL
    else:
        key_name, base_url = "OPENAI_API_KEY", os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get(key_name)
    if not key:
        raise RuntimeError(f"{key_name} is not set (needed for model {model!r}); "
                           "add it to the environment or to .env")
    return key, base_url, api_model


def openai_client(model):
    """An openai.OpenAI client for the model's provider, plus the API model name."""
    import openai
    key, base_url, api_model = provider(model)
    return openai.OpenAI(api_key=key, base_url=base_url), api_model
