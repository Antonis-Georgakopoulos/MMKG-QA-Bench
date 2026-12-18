import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from src.dataset.utils import (
    DatasetType, Type_DocumentName, Type_ComponentId, Type_GCID, Type_Qid, Type_Question, Type_Answer,
    BaseModality, DatasetType, LabelType
)
from src.utils.file_io import read_json_or_jsonl






class Evidence:
    
    def __init__(
        self,
        # modality is Modality or None
        modality:               Union[BaseModality, None],
        document_name:          Type_DocumentName,
        component_id:           Union[Type_ComponentId, None],
        component_label_score:  Union[float, None]
    ):
        self.modality               = modality
        self.document_name          = document_name
        self.component_id           = component_id
        self.component_label_score  = component_label_score
    
        return
    
    def get_modality(self) -> Union[BaseModality, None]:
        return self.modality
    
    def get_document_name(self) -> Type_DocumentName:
        if self.document_name is None:
            return None
        return self.document_name.replace(".json", "").replace("/text", "").replace(".png", "").replace(".jpeg", "").replace(".jpg", "")
    
    def get_component_id(self) -> Union[Type_ComponentId, None]:
        return self.component_id
    
    def get_component_label_score(self) -> Union[float, None]:
        return self.component_label_score









class LabeledQA:
    
    def __init__(self,
        qid:        Type_Qid,
        question:   Type_Question,
        answers:    List[Type_Answer],
        evidences:  List[Evidence],
        question_type: str = "",
        concise_answer: Optional[str] = None,
    ):
        self.qid:       Type_Qid          = qid
        self.question:  Type_Question     = question
        self.answers:   List[Type_Answer] = answers
        self.evidences: List[Evidence]    = evidences
        self.question_type: str           = question_type or ""
        self.concise_answer: Optional[str] = concise_answer if concise_answer else None
        
        return
        
    
    def get_qid(self) -> Type_Qid:
        return self.qid

    def get_question(self) -> Type_Question:
        return self.question

    def get_question_type(self) -> str:
        return self.question_type or ""
    
    def get_answer(self) -> List[Type_Answer]:
        return self.answers

    def get_concise_answer(self) -> Optional[str]:
        return self.concise_answer
    
    def get_evidences(self) -> List[Evidence]:
        return self.evidences
    
    def get_evidences_as_component_id_list(self) -> List[Type_GCID]:
        return [(it.get_document_name(), it.get_component_id()) for it in self.evidences]
    
    def get_vqa_format_evidences(self) -> List[Type_DocumentName]:
        return [it.get_document_name() for it in self.evidences]










class BaseDataset(ABC):

    def __init__(self) -> None:
        
        self._global_cfg:               Dict[str, Any] = None
        self._dataset_cfg:              Dict[str, Any] = None
        self._dataset_directory:        str = None
        self._name:                     str = None
        self._print_name:               str = None
        
        self._dataset_type:             DatasetType = None
        self._label_type:               LabelType = None
        
        self._qid_to_labeled_qa_obj:    Dict[Type_Qid, LabeledQA] = None
        
        self._id_component_map:         Dict[str, Any] = None
        self._url_title_map:            Dict[str, Type_DocumentName] = None
        
        self._image_components_dir:     str = None
        self._image_component_names:    Set[str] = None
        
        self._documents_dir:            str = None
        self._document_names:           Set[Type_DocumentName] = None
        
        return
    
    
    @abstractmethod
    def initiate_dataset(self) -> None:
        """
        Initialize dataset-specific directories and mappings.
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    @abstractmethod
    def _initiate_trivials(self) -> None:
        """
        Initialize dataset-specific paths.
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    
    @property
    def name(self) -> str:
        return self._name
        
    def get_dataset_type(self) -> DatasetType:
        return self._dataset_type
    
    @property
    def dataset_type(self) -> DatasetType:
        return self.get_dataset_type()
    
    def get_label_type(self) -> LabelType:
        return self._label_type
    
    @property
    def label_type(self) -> LabelType:
        return self.get_label_type()
        
    def get_qid_to_answers_list(self) -> Dict[Type_Qid, List[Type_Answer]]:
        return {it.get_qid(): it.get_answer() for it in self._qid_to_labeled_qa_obj.values()}
    
    @property
    def qid_to_answers_list(self) -> Dict[Type_Qid, List[Type_Answer]]:
        return self.get_qid_to_answers_list()   
    
    def get_qid_list(self) -> List[Type_Qid]:
        return list(self._qid_to_labeled_qa_obj.keys())
    
    def get_answers_by_qid(self, qid: Type_Qid) -> List[Type_Answer]:
        return self._qid_to_labeled_qa_obj[qid].get_answer()

    def get_concise_answer_by_qid(self, qid: Type_Qid) -> Optional[str]:
        return self._qid_to_labeled_qa_obj[qid].get_concise_answer()

    def get_qid_to_concise_answer_dict(self) -> Dict[Type_Qid, Optional[str]]:
        return {it.get_qid(): it.get_concise_answer() for it in self._qid_to_labeled_qa_obj.values()}

    @property
    def qid_list(self) -> List[Type_Qid]:
        return self.get_qid_list()
    
    def get_questions_list(self) -> List[Type_Question]:
        return [it.get_question() for it in self._qid_to_labeled_qa_obj.values()]
    
    @property
    def questions_list(self) -> List[Type_Question]:
        return self.get_questions_list()
    
    def get_qid_to_question_dict(self) -> Dict[Type_Qid, Type_Question]:
        return {it.get_qid(): it.get_question() for it in self._qid_to_labeled_qa_obj.values()}
    
    @property
    def qid_to_question_dict(self) -> Dict[Type_Qid, Type_Question]:
        return self.get_qid_to_question_dict()
    
    def get_question_by_qid(self, qid: str) -> Type_Question:
        return self._qid_to_labeled_qa_obj[qid].get_question()
    
    def get_qid_to_labeledqa(self) -> Dict[Type_Qid, LabeledQA]:
        return self._qid_to_labeled_qa_obj
    
    def print_metadata(self) -> None:
        print(f"Number of QIDs with labeled QA objects: {len(self._qid_to_labeled_qa_obj)}")
        return
    
    def pack_qrels_for_vqa(self) -> Dict[Type_Qid, List[Type_DocumentName]]:
        qrels = {}
        for qid, labeled_qa_obj in self._qid_to_labeled_qa_obj.items():
            qrels[qid] = labeled_qa_obj.get_vqa_format_evidences()
            
        return qrels
    
    @property
    def dataset_directory(self) -> str:
        return self._dataset_directory
    
    @property
    def id_component_map(self) -> Dict[str, Any]:
        return self._id_component_map
    
    @property
    def url_title_map(self) -> Dict[str, Type_DocumentName]:
        return self._url_title_map
    
    @property
    def image_components_dir(self) -> str:
        return self._image_components_dir
    
    @property
    def image_component_names(self) -> Set[str]:
        return self._image_component_names
    
    @property
    def documents_dir(self) -> str:
        return self._documents_dir
    
    @property
    def document_names(self) -> Set[Type_DocumentName]:
        return self._document_names
    
    def get_image_abs_path(self, image_name: str) -> str:
        if self._image_components_dir is None:
            raise ValueError("Image components directory is not set.")
        if image_name not in self._image_component_names:
            raise ValueError(f"Image component '{image_name}' not in my list.")
        abs_path = f"{self._image_components_dir}/{image_name}"
        if os.path.exists(abs_path) is False:
            raise ValueError(f"Image absolute path '{abs_path}' does not exist.")
        return abs_path
    
    def get_multimodal_doc_abs_path(self, document_name: Type_DocumentName) -> str:
        if self._documents_dir is None:
            raise ValueError("Documents directory is not set.")
        if document_name not in self._document_names:
            raise ValueError(f"Document '{document_name}' not in my list.")
        abs_path = f"{self._documents_dir}/{document_name}.mmdoc"
        if os.path.exists(abs_path) is False:
            raise ValueError(f"Document absolute path '{abs_path}' does not exist.")
        return abs_path
        
        
    def _parse_labeled_qas(self) -> None:
        
        if self._label_type == LabelType.COMPONENT:
            self._parse_component_labeled_qas()
        elif self._label_type == LabelType.PAGE:
            self._parse_page_labeled_qas()
        else:
            raise ValueError(f"Invalid label type: {self._label_type}")
    
    def _parse_component_labeled_qas(self):
        
        self._qid_to_labeled_qa_obj = {}
        
        qa_pairs_list = read_json_or_jsonl(
            os.path.join(
                self._dataset_directory,
                self._dataset_cfg["labeled_qa_filename"]
            )
        )
        
        for qa_pair in qa_pairs_list:
            
            qid         = qa_pair["qid"]
            question    = qa_pair["question"]
            answers     = [it["answer"] for it in qa_pair["answers"]]
            concise_ans = qa_pair.get("concise_answer")
            question_type = self._extract_question_type(qa_pair)
            
            evidences: list[Evidence] = []
            for evidence_obj in qa_pair["evidences"]:
                
                modality = BaseModality(evidence_obj["modality"])
                if "gold_webpage_title" in evidence_obj: 
                    document_name = evidence_obj["gold_webpage_title"]
                else:
                    document_name = None
                if "gold_component_id" in evidence_obj:
                    component_id = evidence_obj["gold_component_id"]
                else:
                    component_id = None
                if "gold_component_score" in evidence_obj:
                    component_label_score = evidence_obj["gold_component_score"]
                else:
                    component_label_score = None
                evidences.append(Evidence(modality, document_name, component_id, component_label_score))
                
            labeled_qa = LabeledQA(qid, question, answers, evidences, question_type, concise_answer=concise_ans)
            self._qid_to_labeled_qa_obj[qid] = labeled_qa
    
        return
    
    def _parse_page_labeled_qas(self):
        
        self._qid_to_labeled_qa_obj = {}
        
        qa_pairs_list = read_json_or_jsonl(
            os.path.join(
                self._dataset_directory,
                self._dataset_cfg["labeled_qa_filename"]
            )
        )
        
        for qa_pair in qa_pairs_list:
            
            qid         = qa_pair["qid"]
            question    = qa_pair["question"]
            answers     = [it["answer"] for it in qa_pair["answers"]]
            concise_ans = qa_pair.get("concise_answer")
            question_type = self._extract_question_type(qa_pair)
            
            evidences: list[Evidence] = []
            for evidence_obj in qa_pair["evidences"]:
                
                modality = BaseModality(evidence_obj["modality"])
                if "gold_page" in evidence_obj: 
                    document_name = evidence_obj["gold_page"]
                else:
                    document_name = None
                component_id = None
                component_label_score = None
                evidences.append(Evidence(modality, document_name, component_id, component_label_score))
                
            labeled_qa = LabeledQA(qid, question, answers, evidences, question_type, concise_answer=concise_ans)
            self._qid_to_labeled_qa_obj[qid] = labeled_qa
    
        return

    def _extract_question_type(self, qa_pair: Dict[str, Any]) -> str:
        """
        Extract dataset-specific question type from the raw QA object.
        """
        dataset_name = self._name or ""
        try:
            original = qa_pair.get("original", {})
        except Exception:
            original = {}

        def safe_get(path: List[str]) -> Optional[str]:
            cur = qa_pair
            for key in path:
                if isinstance(cur, dict):
                    cur = cur.get(key)
                else:
                    return None
            return cur if isinstance(cur, (str, int, float)) else None

        qtype = ""
        if dataset_name == "_01_multimodalqa":
            qtype = safe_get(["original", "metadata", "type"]) or ""
        elif dataset_name == "_02_mmcoqa":
            qtype = safe_get(["original", "question_type"]) or ""
        elif dataset_name == "_03_webqa":
            qtype = safe_get(["original", "metadata", "type"]) or ""
        else:
            qtype = ""

        return str(qtype) if qtype is not None else ""
        
    
    def _check_sanity(self) -> None:
        assert self._dataset_cfg and self._dataset_directory and self._name and self._print_name \
            and self._qid_to_labeled_qa_obj and self._id_component_map \
            and self._image_components_dir and self._image_component_names and self._documents_dir \
            and self._document_names
        # print(f"[DATASET SANITY CHECK] << {self._name} >>")
        # print(f"[DATASET SANITY CHECK] # QIDs with labeled QA objects: {len(self._qid_to_labeled_qa_obj)}")
        # print(f"[DATASET SANITY CHECK] # Multimodal Documents: {len(self._document_names)}")
        # print(f"[DATASET SANITY CHECK] # Image Components: {len(self._image_component_names)}")
        return
    
    
    
    
if __name__ == "__main__":
    pass
