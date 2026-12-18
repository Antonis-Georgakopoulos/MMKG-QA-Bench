import os

from src.dataset.utils import BaseModality, LabelType, DatasetType
from src.utils.file_io import read_json_or_jsonl, read_yaml
from src.dataset.base_dataset import BaseDataset, LabeledQA, Evidence

from src.utils.directory import dataset_config_dir, mnt_dataset_dir

MMCOQA_NAME = "_02_mmcoqa"
GLOBAL_CFG_FILENAME = "_base.yaml"


class MMCoQA(BaseDataset):
    """
    A dataset class for multimodal question answering datasets.
    """
    
    def __init__(
        self,
        label_type: LabelType = LabelType.COMPONENT
    ) -> None:
        super().__init__()
        self._label_type = label_type
        return
    
    def initiate_dataset(self) -> None:
        
        self._initiate_trivials()
        self._parse_labeled_qas()
        
        self._check_sanity()
        
        return
        
    
    def _initiate_trivials(self) -> None:
        
        self._global_cfg = read_yaml(
            os.path.join(
                dataset_config_dir(),
                MMCOQA_NAME,
                GLOBAL_CFG_FILENAME
            )
        )
        self._dataset_cfg = read_yaml(
            os.path.join(
                dataset_config_dir(),
                MMCOQA_NAME,
                self._label_type.value + ".yaml"
            )
        )
        

        self._dataset_directory = os.path.join(mnt_dataset_dir(), MMCOQA_NAME)
        self._name = self._global_cfg["dataset_name"]
        self._print_name = self._global_cfg["print_name"]
        self._dataset_type = DatasetType(self._global_cfg["dataset_type"])
        
        self._id_component_map = read_json_or_jsonl(
            os.path.join(
                self._dataset_directory,
                self._global_cfg["id_component_map_filaname"]
            )
        )
        
        self._url_title_map = read_json_or_jsonl(
            os.path.join(
                self._dataset_directory,
                self._global_cfg["url_title_map_filename"]
            )
        )
        
        self._image_components_dir = os.path.join(
            self._dataset_directory,
            self._global_cfg["image_components_subdir"]
        )
        
        self._image_component_names = set(os.listdir(self._image_components_dir))
        self._image_component_names = sorted(self._image_component_names)
        
        self._documents_dir = os.path.join(
            self._dataset_directory,
            self._global_cfg["multimodal_documents_subdir"]
        )
        
        self._document_names = set(os.listdir(self._documents_dir))
        self._document_names = sorted(self._document_names)
        
        
        return
    

    
    
if __name__ == "__main__":
    
    dataset = MMCoQA(label_type = LabelType.COMPONENT)
    dataset.initiate_dataset()
    print(f"Dataset Name: {dataset._name}")
    print(f"Number of QAs: {len(dataset.get_qid_to_labeledqa())}")
    
    dataset = MMCoQA(label_type = LabelType.PAGE)
    dataset.initiate_dataset()
    print(f"Dataset Name: {dataset._name}")
    print(f"Number of QAs: {len(dataset.get_qid_to_labeledqa())}")