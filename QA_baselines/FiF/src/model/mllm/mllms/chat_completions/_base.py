from __future__ import annotations

from typing import Dict, Type

from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class ChatCompletionsMLLM(BaseMLLM):
    """Models served through an OpenAI-compatible Chat Completions API (Mistral API, local Ollama)."""

    _CFG_NAME = "mistral_small_3_2"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = self._CFG_NAME
        self._load_cfgs()


def _make_factory(cfg_name: str):
    class _Factory:
        _registry: Dict[LoadMode, Type] = {}

        def __init__(self) -> None:
            self._instance_name = f"ChatCompletions_Factory[{cfg_name}]"
            if LoadMode.REMOTE not in self._registry:
                from src.model.mllm.mllms.chat_completions.client import make_client
                self._registry[LoadMode.REMOTE] = make_client(cfg_name)

        def create(self, mode: LoadMode, **kwargs):
            if mode not in self._registry:
                raise ValueError(f"Unknown load mode: {mode}. Available modes: {list(self._registry.keys())}")
            impl = self._registry[mode]
            print(f"Creating {impl.__name__} for mode: {mode.value}")
            return impl(**kwargs)

    _Factory.__name__ = f"ChatCompletions_Factory_{cfg_name}"
    return _Factory


MistralSmall32_Factory = _make_factory("mistral_small_3_2")
Qwen3_5_9B_Ollama_Factory = _make_factory("qwen3_5_9b_ollama")
