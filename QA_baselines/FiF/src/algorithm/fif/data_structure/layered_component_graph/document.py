import os
import json
from tqdm import tqdm


from src.dataset.utils import ParsedWebKeywords

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component, get_highest_component_id
from src.algorithm.fif.data_structure.layered_component_graph.component.component_factory import ComponentFactory
from src.algorithm.fif.data_structure.layered_component_graph.component.text      import Text
from src.algorithm.fif.data_structure.layered_component_graph.component.table     import Table
from src.algorithm.fif.data_structure.layered_component_graph.component.image     import Image
from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID
from src.algorithm.fif.utils.constants import Modality
import src.utils.file_io as IOUtils


from typing import List, Tuple, Dict, Any, Type


# Register component classes with the factory
ComponentFactory.register(Modality.TEXT.value, Text)
ComponentFactory.register(Modality.TABLE.value, Table)
ComponentFactory.register(Modality.IMAGE.value, Image)
ComponentFactory.register(Modality.SENTENCE.value, Text)
ComponentFactory.register(Modality.TABLE_SEGMENT.value, Table)
ComponentFactory.register(Modality.SUBIMAGE.value, Image)





class DocumentTree:


    def __init__(self,
        file_path,
        images_dir = "",
        subimages_dir = "",
        image_summaries_dir = ""
    ):
        
        self._file_name: str        = os.path.basename(file_path)
        self._title: str            = None
        self._root_node : Node      = None
        
        # Index structure
        self._cid_to_node :         Dict[str, Node]       = {}
        self._modality_to_node :    Dict[Type[Modality], Node] = {}
        
        
        # Specific initiations
        self._generate_from_file(
            file_path,
            images_dir,
            subimages_dir,
            image_summaries_dir
        )
        self._generate_tree_structure()
        
        return


    def get_filename(self) -> str:
        return self._file_name
        
    def get_title(self) -> str: 
        return self._title
    
    def get_root_node(self) -> Node:
        return self._root_node
    
    @property
    def root_node(self) -> Node:
        return self.get_root_node()
    
    def get_component_list(self) -> List[Node]:
        return list(self._cid_to_node.values())
    
    def get_global_component_ids_list(self) -> List[Type_NID]:
        return [(self.get_filename(), component_id) for component_id in self._cid_to_node.keys()]
    
    def get_component_nids(self) -> List[Type_NID]:
        # If the number of "_" in component_id is 1
        return [
            (self.get_filename(), component_id) for component_id in self._cid_to_node.keys()
            if component_id.count("_") == 1
        ]
    
    def get_component_by_cid(self, cid) -> Node:
        return self._cid_to_node.get(cid)

    def get_components_by_modality(self, modality: Modality) -> List[Node]:
        return self._modality_to_node.get(modality.value, [])
    
    def get_cid_to_component(self) -> Dict[str, Node]:
        return self._cid_to_node
    
    def get_component_statistics(self) -> Dict[str, int]:
        statistics = {}
        for modality, components in self._modality_to_node.items():
            statistics[modality] = len(components)
        return statistics

    def set_node_resolver(self, resolver) -> None:
        """Propagate a resolver to all nodes (alias for backward compatibility)."""
        return self.set_node_resolver_for_all_nodes(resolver)

    def set_node_resolver_for_all_nodes(self, resolver) -> None:
        """Propagate a resolver to all nodes so they can resolve NIDs to Node objects."""
        if self._root_node is not None:
            self._root_node.set_resolver(resolver)
        for node in self._cid_to_node.values():
            node.set_resolver(resolver)
        return




    def _generate_from_file(
        self,
        file_path,
        images_dir,
        subimages_dir,
        image_summaries_dir
    ) -> None:

        raw_json = IOUtils.read_json_or_jsonl(file_path)
        self._title = raw_json[ParsedWebKeywords.TITLE.value]

        modalities = [
            Modality.TEXT, Modality.TABLE, Modality.IMAGE,
            Modality.SENTENCE, Modality.TABLE_SEGMENT, Modality.SUBIMAGE
        ]
        
        factory = ComponentFactory()
        
        root_node = Node(nid = (self._file_name, "root"))
        self._root_node = root_node
        self._cid_to_node["root"] = root_node

        for modality in modalities:

            self._modality_to_node[modality.value] = []

            component_id_to_component_obj = raw_json[modality.value]

            if modality == Modality.SUBIMAGE:
                image_dir = subimages_dir
            else:
                image_dir = images_dir

            for cid, raw_component in component_id_to_component_obj.items():
                
                nid = (self._file_name, cid)
                
                node: Node = Node(nid = nid)

                component: Component = factory.create(
                    modality            = modality.value,
                    docname             = file_path,
                    cid                 = cid,
                    document_title      = self._title,
                    hierarchy_dict      = raw_json[ParsedWebKeywords.HIERARCHY.value],
                    raw_component       = raw_component,
                    images_dir          = image_dir,
                    image_summaries_dir = image_summaries_dir
                )
                
                node.set_component(component)

                self._modality_to_node[modality.value].append(node)
                self._cid_to_node[cid] = node

        return
    
    
    def _generate_tree_structure(self):

        layer1_modalities = [
            Modality.TEXT, Modality.TABLE, Modality.IMAGE,
        ]
        
        for modality in layer1_modalities:
            nodes = self._modality_to_node[modality.value]
            for node in nodes:
                
                parent_node = self._root_node
                
                # Set parent-child relationship
                node.set_parent_node(parent_node)
                parent_node.add_child_node(node)
        
        
        layer2_modalities = [
            Modality.SENTENCE, Modality.TABLE_SEGMENT, Modality.SUBIMAGE
        ]
        
        for modality in layer2_modalities:
            nodes = self._modality_to_node[modality.value]
            for node in nodes:
                
                parent_cid = get_highest_component_id(node.cid)
                parent_node = self._cid_to_node[parent_cid]
                
                # Set parent-child relationship
                node.set_parent_node(parent_node)
                parent_node.add_child_node(node)
        
        # # Check if every node has a parent (except root)
        # for cid, node in self._cid_to_node.items():
        #     if node.parent_node is None:
        #         raise ValueError(f"Node with CID {cid} has no parent node.")
            
        # # Traverse from root to print the cid hierarchy (for debugging) in a DFS manner
        # def dfs(node: Node, depth: int = 0):
        #     print("  " * depth + f"- {node.cid}")
        #     for child in node.children_nodes:
        #         dfs(child, depth + 1)
        # dfs(self._root_node)

        pass
        
        
        
        
        
    

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
if __name__ == "__main__":
       

    base_path           = "/abs/path/to/omdr_mountspace/algorithm_artifacts/fif/_02_mmcoqa/multimodal_documents/dev"
    images_dir          = "/abs/path/to/omdr_mountspace/datasets/_02_mmcoqa/image_components/dev"
    subimages_dir       = "/abs/path/to/omdr_mountspace/datasets/_02_mmcoqa/subimage_components/dev"
    image_summaries_dir = "/abs/path/to/omdr_mountspace/datasets/_02_mmcoqa/image_summaries/dev"
    
    parsed_documents = []
    
    # Aggregate statistics
    modality_to_count = {
        Modality.TEXT.value:            0,
        Modality.TABLE.value:           0,
        Modality.IMAGE.value:           0,
        Modality.SENTENCE.value:        0,
        Modality.TABLE_SEGMENT.value:   0,
        Modality.SUBIMAGE.value:        0
    }


    for file_name in tqdm(os.listdir(base_path)):
        file_path = os.path.join(base_path, file_name)
        document = DocumentTree(file_path)
        parsed_documents.append(document)
         
        statistics = document.get_component_statistics()
        
        for modality, count in statistics.items():
            modality_to_count[modality] += count
            
            
    print("Modality statistics:")
    for modality, count in modality_to_count.items():
        print(f"{modality}: {count}")
    print("Total components:", sum(modality_to_count.values()))
    print("Total documents:", len(parsed_documents))
    print("Average components per document:", sum(modality_to_count.values()) / len(parsed_documents))
    
    pass


"""
(base) root@dslab-gpu18:~/omdr_workspace# python3 '/root/omdr_workspace/src/algorithm/fif/data_structure/layered_component_graph/document.py'
100%|███████████████████████████████████████████████████████████████████████████████████████████| 483/483 [00:04<00:00, 106.87it/s]
Modality statistics:
text: 8458
table: 5273
image: 765
sentence: 32806
table_segment: 42261
subimage: 1387
Total components: 90950
Total documents: 483
Average components per document: 188.3022774327122
"""
