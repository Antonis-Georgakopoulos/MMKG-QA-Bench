"""FB15K-237 knowledge graph + its question sets (config/dataset/fb15k237/_base.yaml). Logic: _20_kg.KGQADataset."""

from src.dataset.datasets._20_kg import KGQADataset

FB15K237_NAME = "fb15k237"


class FB15K237(KGQADataset):
    NAME = FB15K237_NAME
