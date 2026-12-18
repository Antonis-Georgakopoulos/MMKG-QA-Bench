from __future__ import annotations

from typing import Dict, Type

from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class QwenUvA(BaseMLLM):
    """Self-hosted Qwen models behind the UvA LiteLLM proxy (Chat Completions only)."""

    _CFG_NAME = "qwen3_6_uva"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = self._CFG_NAME
        self._load_cfgs()


def _make_factory(cfg_name: str):
    class _Factory:
        _registry: Dict[LoadMode, Type] = {}

        def __init__(self) -> None:
            self._instance_name = f"QwenUvA_Factory[{cfg_name}]"
            if LoadMode.REMOTE not in self._registry:
                from src.model.mllm.mllms.qwen_uva.client import make_client
                self._registry[LoadMode.REMOTE] = make_client(cfg_name)

        def create(self, mode: LoadMode, **kwargs):
            if mode not in self._registry:
                raise ValueError(f"Unknown load mode: {mode}. Available modes: {list(self._registry.keys())}")
            impl = self._registry[mode]
            print(f"Creating {impl.__name__} for mode: {mode.value}")
            return impl(**kwargs)

    _Factory.__name__ = f"QwenUvA_Factory_{cfg_name}"
    return _Factory


Qwen3_6UvA_Factory = _make_factory("qwen3_6_uva")
Qwen3_5UvA_Factory = _make_factory("qwen3_5_uva")
Qwen3_5_9B_Ollama_Factory = _make_factory("qwen3_5_9b_ollama")
MistralLarge4UvA_Factory = _make_factory("mistral_large_4_uva")
MistralSmall32UvA_Factory = _make_factory("mistral_small_3_2_uva")
Qwen25VLUvA_Factory = _make_factory("qwen2_5_vl_uva")
