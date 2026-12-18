from __future__ import annotations

from typing import Dict, Type

from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class GPT6LunaUvA(BaseMLLM):
    """gpt-6-luna through the UvA LiteLLM proxy (OpenAI-compatible, Responses API)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "gpt6_luna_uva"
        self._load_cfgs()
        return


class GPT6LunaUvA_Factory:

    _registry: Dict[LoadMode, Type[GPT6LunaUvA]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "GPT6LunaUvA_Factory"
        self._ensure_defaults_registered()

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[GPT6LunaUvA]) -> None:
        cls._registry[mode] = implementation

    @classmethod
    def _ensure_defaults_registered(cls) -> None:
        if cls._registry:
            return
        from src.model.mllm.mllms.gpt6_luna_uva.client import GPT6LunaUvA_Client
        cls.register(LoadMode.REMOTE, GPT6LunaUvA_Client)

    def create(self, mode: LoadMode, **kwargs) -> GPT6LunaUvA:
        if mode not in self._registry:
            raise ValueError(f"Unknown load mode: {mode}. Available modes: {list(self._registry.keys())}")
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
