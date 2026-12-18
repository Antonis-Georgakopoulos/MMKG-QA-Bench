import json
import os
import re
import shutil

from typing import Any, Dict, Optional



def get_component_id(s: str) -> str:
    parts = s.split('_')
    return '_'.join(parts[:2])



def index_to_dict(index_dict: list) -> dict:
    """
    Convert a list of indices to a dictionary.

    Args:
        index_list (list): List of indices.

    Returns:
        dict: Dictionary with indices as keys and their positions as values.
    """
    
    reversed_dict = {}
    for key in index_dict:
        if key in reversed_dict:
            raise ValueError(f"Duplicate key found: {key}")
        reversed_dict[index_dict[key]] = int(key)

    return reversed_dict


def parse_json_safely(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags = re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None
