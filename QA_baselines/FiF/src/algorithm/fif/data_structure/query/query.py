from __future__ import annotations

import os
import json
from tqdm import tqdm
import torch
from typing import List, Dict, Tuple, Type


from src.dataset.base_dataset import BaseDataset
from src.algorithm.fif.data_structure.io.artifact_manager import ArtifactManager
from src.algorithm.fif.failure_is_feedback.parameters import FIFParameters

from src.utils.file_io import read_json_or_jsonl, index_to_dict







class Subquery:
    
    def __init__(self,
        sqid: str,
        subquery: str,
        modality: str,
        
        modality_aware_embedding: torch.Tensor,
    ):
        self.sqid: str = sqid
        self.subquery: str = subquery
        
        self.modality: str = modality
        
        self.modality_aware_embedding: torch.Tensor = modality_aware_embedding
        
        return
        
    def __repr__(self):
        return f"Subquery(sqid={self.sqid}, question={self.subquery}, modality={self.modality})"
    
    def __str__(self):
        return f"Subquery(sqid={self.sqid}, question={self.subquery}, modality={self.modality})"
    
    def get_sqid(self) -> str:
        return self.sqid
    
    def get_question(self) -> str:
        return self.subquery
    
    def get_modality(self) -> str:
        return self.modality
    
    def get_modality_aware_embedding(self) -> torch.Tensor:
        return self.modality_aware_embedding
    
    def get_sqid_embedding_pair(self) -> Tuple[str, torch.Tensor]:
        return (self.sqid, self.modality_aware_embedding)



class Query:
    
    def __init__(self, 
        qid: str, 
        question: str,
        embedding: torch.Tensor,
        subqueries_list: List[Subquery]
    ):
        self.qid:               str = qid
        self.question:           str = question
        self.embedding:         torch.Tensor = embedding
        self.subqueries_list:   List[Subquery] = subqueries_list
        
    def __repr__(self):
        return f"Question(qid={self.qid}, question={self.question})"
    
    def __str__(self):
        return f"Question(qid={self.qid}, question={self.question})"
    
    def get_qid(self) -> str:
        return self.qid
    
    def get_question(self) -> str:
        return self.question
    
    def get_embedding(self) -> torch.Tensor:
        return self.embedding
    
    def get_subqueries_list(self) -> List[Subquery]:
        return self.subqueries_list
    
    def get_subquery_embedding_list(self) -> List[torch.Tensor]:
        """
        Get the list of subquery embeddings.
        
        Returns:
            List[torch.Tensor]: The list of subquery embeddings.
        """
        return [subquery.get_modality_aware_embedding() for subquery in self.subqueries_list]


        
        
        
        
class QueryManager:
    
    
    def __init__(
        self,
        dataset: BaseDataset,
        artifacts_manager: ArtifactManager,
        parameters: FIFParameters
    ) -> None:
        
        self._qid_to_question: Dict[str, Type[Query]] = None
        
        self._initialize(
            dataset = dataset,
            artifacts_manager = artifacts_manager,
            parameters = parameters
        )
        
        return
        
        

    
    def _initialize(
        self,
        dataset: BaseDataset,
        artifacts_manager: ArtifactManager,
        parameters: FIFParameters
    ) -> None:
        
        embedder_model = parameters.embedder_model
        
        qid_to_question = dataset.get_qid_to_question_dict()
        subqueries_path = os.path.join(
            artifacts_manager.query_decompositions_path,
            "subqueries_with_modality.json"
        )

        # The FiF retriever only reads the question text (it embeds subtasks online). The precomputed
        # LILaC query/subquery embeddings below are optional: without them, questions carry text only.
        query_embeddings_file = os.path.join(artifacts_manager.embeddings_path, embedder_model, "query.pt")
        if not (os.path.exists(subqueries_path) and os.path.exists(query_embeddings_file)):
            print(f"[QueryManager] No precomputed query/subquery embeddings for {dataset.name}; "
                  f"loading question text only.")
            self._qid_to_question = {
                qid: Query(qid=qid, question=question, embedding=None, subqueries_list=[])
                for qid, question in qid_to_question.items()
            }
            return
        qid_to_subquery_dict    = read_json_or_jsonl(subqueries_path)
        
        query_embeddings_path = os.path.join(
            artifacts_manager.embeddings_path,
            embedder_model,
            "query.pt"
        )
        print(f"Loading query embeddings from {query_embeddings_path}")
        query_embeddings        = torch.load(query_embeddings_path)
        
        query_indices_path = os.path.join(
            artifacts_manager.embeddings_path,
            embedder_model,
            "query.json"
        )
        query_indices           = read_json_or_jsonl(query_indices_path)
        qid_to_index            = index_to_dict(query_indices)
        
        modality_aware_subquery_embeddings_path = os.path.join(
            artifacts_manager.embeddings_path,
            embedder_model,
            "subqueries.pt"
        )
        print(f"Loading subquery embeddings from {modality_aware_subquery_embeddings_path}")
        modality_aware_embeddings           = torch.load(modality_aware_subquery_embeddings_path)
        
        modality_aware_subquery_indices_path = os.path.join(
            artifacts_manager.embeddings_path,
            embedder_model,
            "subqueries.json"
        )
        modality_aware_embedding_index      = read_json_or_jsonl(modality_aware_subquery_indices_path)
        sqid_to_modality_aware_index        = index_to_dict(modality_aware_embedding_index)
        
        
        self._qid_to_question : Dict[str, Query] = {}
        
        for qid, question in qid_to_question.items():
            embedding = query_embeddings[qid_to_index[qid]]
            
            subqueries_list = []
            
            subqueries_obj = qid_to_subquery_dict[qid]

            for subquery_obj in subqueries_obj["subqueries"]:
                sqid = subquery_obj["sqid"]
                subquery = subquery_obj["subquery"]
                try:
                    modality = subquery_obj["modality"]
                except:
                    modality = "text"
                
                modality_aware_embedding    = modality_aware_embeddings[sqid_to_modality_aware_index[sqid]]
                
                subquery_obj = Subquery(
                    sqid = sqid, 
                    subquery = subquery, 
                    modality = modality, 
                    modality_aware_embedding = modality_aware_embedding
                )
                
                subqueries_list.append(subquery_obj)
            
            self._qid_to_question[qid] = Query(
                qid = qid, 
                question = question, 
                embedding = embedding, 
                subqueries_list = subqueries_list
            )

        # Check if all values in `qid_to_question` are not None
        for qid, question in self._qid_to_question.items():
            if question is None:
                raise ValueError(f"Question with qid {qid} is None.")

        return
    
        
    def get_qid_list(self):
        """
        Get the list of qids.
        
        Returns:
            List[str]: The list of qids.
        """
        return list(self._qid_to_question.keys())
    
    def get_embedding_by_qid(self, qid):
        """
        Get the embedding of a question by its qid.
        
        Args:
            qid (str): The qid of the question.
            
        Returns:
            torch.Tensor: The embedding of the question.
        """
        return self._qid_to_question[qid].get_embedding()
    
    def get_question_instance_by_qid(self, qid):
        """
        Get the Question instance by qid.
        
        Args:
            qid (str): The qid of the question.
            
        Returns:
            Question: The Question instance.
        """
        return self._qid_to_question[qid]
    
    def get_subquery_list_by_qid(self, qid):
        """
        Get the list of subqueries by qid.
        
        Args:
            qid (str): The qid of the question.
            
        Returns:
            List[Subquery]: The list of subqueries.
        """
        return self._qid_to_question[qid].get_subqueries_list()