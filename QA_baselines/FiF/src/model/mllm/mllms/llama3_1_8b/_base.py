
from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class Llama3_1_8B(BaseMLLM):
    """
    Base class for Meta-Llama-3.1-8B-Instruct model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        self._model_name = "llama3_1_8b"
        self._load_cfgs()

        return


class Llama3_1_8B_Factory:
    """
    Factory class for creating Llama3.1-8B model instances based on load mode.

    Usage:
        factory = Llama3_1_8B_Factory()
        model = factory.create(mode=LoadMode.LOCAL, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[LoadMode, Type[Llama3_1_8B]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "Llama3_1_8B_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[Llama3_1_8B]) -> None:
        """Register a concrete implementation for a specific load mode."""
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> Llama3_1_8B:
        """Create a Llama3.1-8B instance based on the specified load mode."""
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
