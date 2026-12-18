from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class ClaudeHaiku(BaseMLLM):
    """
    Base class for Anthropic Claude Haiku model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        self._model_name = "claude_haiku"
        self._load_cfgs()

        return


class ClaudeHaiku_Factory:
    """
    Factory class for creating Claude Haiku model instances based on load mode.

    Usage:
        factory = ClaudeHaiku_Factory()
        model = factory.create(mode=LoadMode.REMOTE, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[LoadMode, Type[ClaudeHaiku]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "ClaudeHaiku_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[ClaudeHaiku]) -> None:
        """Register a concrete implementation for a specific load mode."""
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> ClaudeHaiku:
        """Create a Claude Haiku instance based on the specified load mode."""
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
