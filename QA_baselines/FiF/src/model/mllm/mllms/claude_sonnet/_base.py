from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class ClaudeSonnet(BaseMLLM):
    """
    Base class for Anthropic Claude Sonnet model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        self._model_name = "claude_sonnet"
        self._load_cfgs()

        return


class ClaudeSonnet_Factory:
    """
    Factory class for creating Claude Sonnet model instances based on load mode.

    Usage:
        factory = ClaudeSonnet_Factory()
        model = factory.create(mode=LoadMode.REMOTE, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[LoadMode, Type[ClaudeSonnet]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "ClaudeSonnet_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[ClaudeSonnet]) -> None:
        """Register a concrete implementation for a specific load mode."""
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> ClaudeSonnet:
        """Create a Claude Sonnet instance based on the specified load mode."""
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
