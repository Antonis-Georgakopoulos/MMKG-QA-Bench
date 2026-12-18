from __future__ import annotations

from typing import Dict, Type

from src.model.embedder.base_embedder import BaseEmbedder
from src.model.mllm.utils.constants import LoadMode


class JinaClipV2(BaseEmbedder):
    """
    Base class for jina-clip-v2 (text + image, one shared 1024-d space).
    Concrete implementations are created via the factory.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "jinaclipv2"
        self._load_cfgs()
        return


class JinaClipV2_Factory:
    """
    Usage:
        model = JinaClipV2_Factory().create(mode=LoadMode.LOCAL)
    """

    _registry: Dict[LoadMode, Type[JinaClipV2]] = {}

    def __init__(self) -> None:
        self._instance_name: str = "JinaClipV2Factory"
        self._ensure_defaults_registered()

    @classmethod
    def register(cls, mode: LoadMode, implementation: Type[JinaClipV2]) -> None:
        cls._registry[mode] = implementation

    @classmethod
    def _ensure_defaults_registered(cls) -> None:
        if cls._registry:
            return
        from src.model.embedder.embedders.jinaclipv2.local import JinaClipV2Local
        cls.register(LoadMode.LOCAL, JinaClipV2Local)

    def create(self, mode: LoadMode, **kwargs) -> JinaClipV2:
        if mode not in self._registry:
            raise ValueError(f"Unknown load mode: {mode}. Available modes: {list(self._registry.keys())}")
        implementation_class = self._registry[mode]
        print(f"Creating {implementation_class.__name__} for mode: {mode.value}")
        return implementation_class(**kwargs)
