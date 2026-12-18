from typing import Any, Dict, List, Optional, Set, Tuple, Union
from enum import Enum, unique

from src.utils.constants import BaseModality, add_enum_utilities

from env import WORK_DIRECTORY


# Type definitions


Type_Qid            = str
Type_Question       = str
Type_Answer         = str
Type_DocumentName   = str
Type_ComponentId    = str

Type_GCID           = Tuple[Type_DocumentName, Type_ComponentId]





@unique
@add_enum_utilities
class DatasetType(Enum):
    MULTIMODALQA   = "multimodalqa"
    VQA             = "vqa"


# Constant container classes
    
@unique
@add_enum_utilities
class ModalityIndicator(Enum):
    IMAGE           = "i"
    TEXT            = "p"
    TABLE           = "t"
    HEADER          = "h"
    
    
@unique
@add_enum_utilities
class ParsedWebKeywords(Enum):
    TITLE           = "title"
    HIERARCHY       = "hierarchy"
    ID_SEQUENCE     = "id_sequence"
    ID_TO_COMPONENT = "id_to_component"
    ID_TO_HTML      = "id_to_html"
    
    
@unique
@add_enum_utilities
class MMDocConstants(Enum):
    COMPONENTS  = "COMPONENTS"
    
    
@unique
@add_enum_utilities
class LabelType(Enum):
    COMPONENT   = "component"
    PAGE        = "page"




# Manipulative functions

def component_id_to_modality(component_id: str) -> BaseModality:
    """
    Convert a component ID to its modality.
    
    Args:
        component_id (str): The component ID.
        
    Returns:
        Modality: The modality of the component.
    """
    if component_id.startswith(ModalityIndicator.IMAGE.value):
        return BaseModality.IMAGE
    elif component_id.startswith(ModalityIndicator.TEXT.value):
        return BaseModality.TEXT
    elif component_id.startswith(ModalityIndicator.TABLE.value):
        return BaseModality.TABLE
    else:
        return None