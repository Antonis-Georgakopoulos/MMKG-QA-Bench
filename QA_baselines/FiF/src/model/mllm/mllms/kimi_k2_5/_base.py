
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class KimiK2_5(BaseMLLM):
    """Base class for Kimi K2.5 model implementations."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "kimi_k2_5"
        self._load_cfgs()


class KimiK2_5_Factory:
    """Factory class for creating Kimi K2.5 model instances."""

    _registry: Dict[LoadMode, Type[KimiK2_5]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "KimiK2_5_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[KimiK2_5]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> KimiK2_5:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
