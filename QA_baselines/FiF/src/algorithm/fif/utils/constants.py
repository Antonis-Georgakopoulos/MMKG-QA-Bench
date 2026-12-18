
from enum import Enum, unique
from typing import List, Dict, Optional, Tuple, Any
from src.utils.constants import add_enum_utilities



@unique
@add_enum_utilities
class Modality(Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    
    SENTENCE = "sentence"
    PROPOSITION = "proposition"
    
    TABLE_SEGMENT = "table_segment"
    
    SUBIMAGE = "subimage"

    # Class method to get all modalities
    @classmethod
    def get_all_modalities(cls):
        return [
            Modality.TEXT, 
            Modality.TABLE, 
            Modality.IMAGE, 
            Modality.SENTENCE, 
            Modality.PROPOSITION, 
            Modality.TABLE_SEGMENT, 
            Modality.SUBIMAGE
        ]



@unique
@add_enum_utilities
class EmbeddingMode(Enum):
    IMAGE = "image"
    SUMMARY = "summary"
    OCR = "ocr"



@unique
@add_enum_utilities
class LCGLayer(Enum):
    DOC = 0
    COMP = 1
    SUBCOMP = 2