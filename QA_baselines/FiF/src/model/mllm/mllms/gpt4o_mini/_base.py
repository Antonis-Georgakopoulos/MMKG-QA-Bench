from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class GPT4oMini(BaseMLLM):
    """
    Base class for OpenAI GPT-4o-mini model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "gpt4o_mini"
        self._load_cfgs()


class GPT4oMini_Factory:
    """
    Factory class for creating GPT-4o-mini model instances based on load mode.

    Usage:
        factory = GPT4oMini_Factory()
        model = factory.create(mode=LoadMode.REMOTE, **kwargs)
    """

    _registry: Dict[LoadMode, Type[GPT4oMini]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "GPT4oMini_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[GPT4oMini]) -> None:
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> GPT4oMini:
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
