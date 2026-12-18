
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class GLM4_6V_OpenRouter(BaseMLLM):
    """Base class for GLM-4.6V via OpenRouter."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "glm_4_6v_openrouter"
        self._load_cfgs()


class GLM4_6V_OpenRouter_Factory:
    """Factory class for creating GLM-4.6V OpenRouter model instances."""

    _registry: Dict[LoadMode, Type[GLM4_6V_OpenRouter]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "GLM4_6V_OpenRouter_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[GLM4_6V_OpenRouter]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> GLM4_6V_OpenRouter:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
