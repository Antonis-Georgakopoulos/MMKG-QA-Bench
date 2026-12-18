
from enum import Enum, unique
from typing import Optional



def add_enum_utilities(cls):
    @classmethod
    def from_value(cls_, value: Optional[str]):
        if value is None:
            return None
        try:
            return cls_(value)
        except ValueError:
            raise ValueError(f"No {cls_.__name__} with value: {value}") from None

    def __str__(self):
        return str(self.value)

    cls.from_value = from_value
    cls.__str__ = __str__
    return cls



@unique
@add_enum_utilities
class BaseModality(Enum):
    TEXT    = "text"
    TABLE   = "table"
    IMAGE   = "image"

    # Class method to get all modalities
    @classmethod
    def get_all_modalities(cls):
        return [
            BaseModality.TEXT, 
            BaseModality.TABLE, 
            BaseModality.IMAGE, 
        ]



