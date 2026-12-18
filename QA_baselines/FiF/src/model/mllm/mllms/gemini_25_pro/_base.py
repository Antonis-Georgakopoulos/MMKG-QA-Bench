
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class Gemini25Pro(BaseMLLM):
    """
    Base class for Google Gemini 2.5 Pro model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        self._model_name = "gemini_25_pro"
        self._load_cfgs()

        return


class Gemini25Pro_Factory:
    """
    Factory class for creating Gemini 2.5 Pro model instances based on load mode.

    Usage:
        factory = Gemini25Pro_Factory()
        model = factory.create(mode=LoadMode.REMOTE, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[LoadMode, Type[Gemini25Pro]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "Gemini25Pro_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[Gemini25Pro]) -> None:
        """Register a concrete implementation for a specific load mode."""
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> Gemini25Pro:
        """Create a Gemini 2.5 Pro instance based on the specified load mode."""
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
