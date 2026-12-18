from typing import Dict, Type

from src.dataset.base_dataset import BaseDataset
from src.dataset.datasets._01_multimodalqa import MultimodalQA, MULTIMODALQA_NAME
from src.dataset.datasets._02_mmcoqa import MMCoQA, MMCOQA_NAME
from src.dataset.datasets._03_webqa import WebQA, WEBQA_NAME
from src.dataset.datasets._11_mpdocvqa import MPDocVQA, MPDOCVQA_NAME
from src.dataset.datasets._12_slidevqa import SlideVQA, SLIDEVQA_NAME
from src.dataset.datasets._13_infovqa import InfoVQA, INFOVQA_NAME
from src.dataset.datasets._21_db15k import DB15K, DB15K_NAME
from src.dataset.datasets._22_fb15k237 import FB15K237, FB15K237_NAME


# Initiator parameter: LabelType label_type


DATASET_REGISTRY: Dict[str, Type[BaseDataset]] = {
    MULTIMODALQA_NAME:  MultimodalQA,
    MMCOQA_NAME:        MMCoQA,
    WEBQA_NAME:         WebQA,
    MPDOCVQA_NAME:      MPDocVQA,
    SLIDEVQA_NAME:      SlideVQA,
    INFOVQA_NAME:       InfoVQA,
    DB15K_NAME:         DB15K,
    FB15K237_NAME:      FB15K237,
}
