
from typing import Dict, Type, Union

from src.model.embedder.base_embedder import BaseEmbedder

from src.model.embedder.embedders.mmembed._base import MMEmbed, MMEmbed_Factory
from src.model.embedder.embedders.nvembed_v2._base import NVEmbedV2, NVEmbedV2_Factory
from src.model.embedder.embedders.jinaclipv2._base import JinaClipV2, JinaClipV2_Factory


EMBEDDER_REGISTRY: Dict[str, Type[BaseEmbedder]] = {
    "mmembed": MMEmbed_Factory,
    "nvembed_v2": NVEmbedV2_Factory,
    "jinaclipv2": JinaClipV2_Factory,
}