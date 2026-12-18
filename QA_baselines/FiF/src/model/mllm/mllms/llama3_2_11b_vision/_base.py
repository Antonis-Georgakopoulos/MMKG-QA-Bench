
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class Llama3_2_11B_Vision(BaseMLLM):
    """Base class for Llama 3.2 11B Vision model implementations."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "llama3_2_11b_vision"
        self._load_cfgs()


class Llama3_2_11B_Vision_Factory:
    """Factory class for creating Llama 3.2 11B Vision model instances."""

    _registry: Dict[LoadMode, Type[Llama3_2_11B_Vision]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "Llama3_2_11B_Vision_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[Llama3_2_11B_Vision]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> Llama3_2_11B_Vision:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
