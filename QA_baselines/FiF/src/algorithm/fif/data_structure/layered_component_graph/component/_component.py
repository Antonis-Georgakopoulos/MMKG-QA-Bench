import os
import json
import yaml

from abc import ABC, abstractmethod
from copy import deepcopy

from src.dataset.utils import MMDocConstants

from typing import Any, Dict, List, Tuple, Optional

Type_NID  = Tuple[str, str]  # (filename, component_id)


class Component(ABC):
    
    def __init__(self, 
        docname: str,
        cid: str,
        document_title: str,
        hierarchy_dict: dict,
        raw_component: dict,
        images_dir: str = "",
        image_summaries_dir: str = ""
    ):
        
        self._docpath               = docname
        self._doctitle              = document_title
        self._cid                   = cid
        self._hierarchy_path        = []
        
        self._raw_component         = raw_component
        
        self._images_dir            = images_dir
        self._image_summaries_dir   = image_summaries_dir
        self._set_hierarchy_path(hierarchy_dict)
        
        return 
        
        
    def get_docpath(self):
        return self._docpath
        
    def get_doctitle(self):
        return self._doctitle
    
    def get_id(self):
        return self._cid
    
    def get_nid(self) -> Type_NID:
        # get base filename
        base_filename = os.path.basename(self._docpath)
        return (base_filename, self._cid)
    
    def get_highest_component_id(self):
        return self._cid.split("_")[0] + "_" + self._cid.split("_")[1]
    
    def get_hierarchy_path(self):
        return self._hierarchy_path
    
    def get_serialized_hierarchy_path(self):
        return ', '.join(self._hierarchy_path)
    
    def get_component_object(self):
        return self._raw_component
        
        
        
    @abstractmethod
    def serialize(self, mode) -> Any:
        # mode: ["image", "summary", "ocr"]
        raise NotImplementedError("The method serialize_component() is not implemented in the Component class.")
        
    @abstractmethod
    def serialize_into_prompt(self, next_image_idx) -> Tuple[str, List[str], int]:
        raise NotImplementedError("The method serialize_into_prompt() is not implemented in the Component class.")
    
    @abstractmethod
    def get_hyperlinked_filenames(self) -> List[str]:
        raise NotImplementedError("The method get_edges() is not implemented in the Component class.")
        
        
        

    def _get_image_abs_path(self, image_filename):
        # image_filepath = os.path.join(self._images_dir[0], image_filename)
        image_filepath = os.path.join(self._images_dir, image_filename)
        
        if not os.path.exists(image_filepath):
            return None
        return image_filepath
    
    def _get_image_summary(self, image_filename):
        # Get basename, remove extension, and add .txt
        image_filename = os.path.basename(image_filename)
        image_filename = os.path.splitext(image_filename)[0] + ".txt"
        image_summary_path = os.path.join(self._image_summaries_dir, image_filename)
        if not os.path.exists(image_summary_path):
            return None
        with open(image_summary_path, 'r') as file:
            image_summary = file.read()
        return image_summary
    
    def _set_hierarchy_path(self, hierarchy_dict):
        found, cursor = self._locate_hierarchy_recursive(hierarchy_dict, self._cid, [])
        if found:
            self._hierarchy_path = cursor
        return 
    
    def _locate_hierarchy_recursive(self, hierarchy, component_id, cursor):
        # base case: did we find it in this node's COMPONENTS list?
        comps = hierarchy.get(MMDocConstants.COMPONENTS.value, [])
        if component_id in comps:
            return True, cursor

        # otherwise, dive into each child subtree
        for key, subtree in hierarchy.items():
            if key == MMDocConstants.COMPONENTS.value:
                continue

            new_cursor = cursor + [key]
            found, path = self._locate_hierarchy_recursive(subtree, component_id, new_cursor)
            if found:
                return True, path

        # not here
        return False, cursor
    


def get_highest_component_id(component_id):
    return component_id.split("_")[0] + "_" + component_id.split("_")[1]