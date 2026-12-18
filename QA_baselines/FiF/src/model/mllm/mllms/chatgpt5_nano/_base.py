from __future__ import annotations

from typing import Type, Dict
from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.utils.constants import LoadMode


class ChatGPT5_Nano(BaseMLLM):
    """
    Base class for ChatGPT-5-nano model implementations.
    Concrete implementations should be created via the factory.
    """

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        self._model_name = "chatgpt5_nano"
        self._load_cfgs()

        return


class ChatGPT5_Nano_Factory:
    """
    Factory class for creating ChatGPT-5-nano model instances based on load mode.

    Usage:
        factory = ChatGPT5_Nano_Factory()
        model = factory.create(mode=LoadMode.REMOTE, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[LoadMode, Type[ChatGPT5_Nano]] = {}

    def __init__(self) -> None:
        # Instance initializer retained for potential future state
        self._instance_name: str = "ChatGPT5_Nano_Factory"

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[ChatGPT5_Nano]) -> None:
        """
        Register a concrete implementation for a specific load mode.

        Args:
            mode: The LoadMode (LOCAL or REMOTE)
            implementation: The concrete class to instantiate for this mode
        """
        cls._registry[mode] = implementation

    def create(self, mode: LoadMode, **kwargs) -> ChatGPT5_Nano:
        """
        Create a ChatGPT-5-nano instance based on the specified load mode.

        Args:
            mode: LoadMode.LOCAL for local inference or LoadMode.REMOTE for remote server
            **kwargs: Additional arguments to pass to the model constructor

        Returns:
            An instance of the appropriate ChatGPT5_Nano implementation

        Raises:
            ValueError: If the mode is not registered
        """
        if mode not in self._registry:
            raise ValueError(
                f"Unknown load mode: {mode}. "
                f"Available modes: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
