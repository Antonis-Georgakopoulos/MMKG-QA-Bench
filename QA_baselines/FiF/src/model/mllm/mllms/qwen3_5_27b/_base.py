
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class Qwen3_5_27B(BaseMLLM):
    """Base class for Qwen3.5-27B model implementations."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "qwen3_5_27b"
        self._load_cfgs()


class Qwen3_5_27B_Factory:
    """Factory class for creating Qwen3.5-27B model instances."""

    _registry: Dict[LoadMode, Type[Qwen3_5_27B]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "Qwen3_5_27B_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[Qwen3_5_27B]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> Qwen3_5_27B:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
