
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class GLM4_6V(BaseMLLM):
    """Base class for GLM-4.6V model implementations."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "glm_4_6v"
        self._load_cfgs()


class GLM4_6V_Factory:
    """Factory class for creating GLM-4.6V model instances."""

    _registry: Dict[LoadMode, Type[GLM4_6V]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "GLM4_6V_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[GLM4_6V]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> GLM4_6V:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
