"""DB15K knowledge graph + its question sets (config/dataset/db15k/_base.yaml). Logic: _20_kg.KGQADataset."""

from src.dataset.datasets._20_kg import KGQADataset

DB15K_NAME = "db15k"


class DB15K(KGQADataset):
    NAME = DB15K_NAME
