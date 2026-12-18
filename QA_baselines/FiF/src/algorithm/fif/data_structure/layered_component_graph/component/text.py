
import os
import re
import json

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from typing import List, Any, Tuple



class Text(Component):
    
    
    def __init__(self, 
        docname: str,
        cid: str, 
        document_title: str, 
        hierarchy_dict: dict, 
        raw_component: dict,
        images_dir: str = "",
        image_summaries_dir: str = ""
    ):

        super().__init__(
            docname = docname, 
            cid = cid, 
            document_title = document_title, 
            hierarchy_dict = hierarchy_dict, 
            raw_component = raw_component
        )
        self.text = self._raw_component["text"]
        
        return 


    

    def serialize(self, mode = None) -> Any:
        
        serialized_metadata = f"{self._doctitle} [SEP] {self.get_serialized_hierarchy_path()} [SEP] "

        serialization = serialized_metadata + self.text
        serialization = serialization.replace("\n", " ")
        serialization = serialization.replace("\t", " ")
        
        embedding_obj = {
            "id": [self._docpath, self._cid],
            "target": {
                "text": serialization,
                "images": []
            }
        }

        return embedding_obj
    


    def serialize_into_prompt(self, next_image_idx):
                
        prompt = "/*\n"
        prompt += "[Passage]\n"
        prompt += "Title: " + self._doctitle + "\n"
        prompt += "Section: " + ", ".join(self._hierarchy_path) + "\n\n"
        prompt += self.text
        prompt += "\n*/\n\n"
        
        return prompt, [], next_image_idx
    
    
    def get_text_object_for_split(self) -> Any:
        
        obj = {
            "title": self._doctitle,
            "section": self._hierarchy_path,
            "text": self.text
        }
        
        return obj
    
    
    def get_hyperlinked_filenames(self) -> List[str]:
        
        if "edges" not in self._raw_component:
            return []
        
        edges = []
        for edge_obj in self._raw_component["edges"]:
            edges.append(edge_obj["edge"])
        
        return edges