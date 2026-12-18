"""OpenAI-compatible client that sends each call to the provider of its model name.

  gpt-*      -> OpenAI   (OPENAI_API_KEY)
  mistral-*  -> Mistral  (MISTRAL_API_KEY), through its OpenAI-compatible API

Use it like openai.OpenAI(): client.chat.completions.create(model=..., ...).
Keys are read from the environment, or from a .env file in this folder or at the
benchmark repository's root.
"""
import os
from pathlib import Path

import openai
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
for _env in (HERE / ".env", HERE.parent.parent / ".env"):  # earlier files win
    load_dotenv(_env)

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
API_MODEL = {"mistral-small-3.2": "mistral-small-2506"}  # our name -> the provider's API name

_clients = {}


def _client(model):
    is_mistral = model.startswith("mistral")
    key_name = "MISTRAL_API_KEY" if is_mistral else "OPENAI_API_KEY"
    if key_name not in _clients:
        if not os.environ.get(key_name):
            raise RuntimeError(f"{key_name} is not set (needed for model {model!r}); add it to .env")
        _clients[key_name] = openai.OpenAI(api_key=os.environ[key_name],
                                           base_url=MISTRAL_BASE_URL if is_mistral else None)
    return _clients[key_name]


class _Completions:
    def create(self, **kwargs):
        model = kwargs["model"]
        kwargs["model"] = API_MODEL.get(model, model)
        if model.startswith("mistral"):
            kwargs.pop("reasoning_effort", None)  # OpenAI-only parameter
        return _client(model).chat.completions.create(**kwargs)


class _Chat:
    def __init__(self):
        self.completions = _Completions()


class Client:
    def __init__(self):
        self.chat = _Chat()
