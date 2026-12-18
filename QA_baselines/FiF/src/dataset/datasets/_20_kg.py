"""
Base class for knowledge-graph question sets (DB15K, FB15K-237, ...) as FiF datasets.

There are no documents: the graph is built from the KG files by KGGraph.from_source
(src/algorithm/fif/data_structure/kg_graph), with the KGSource named in the config (kg_source).
This class only provides what FiF reads from a dataset: its name, the questions, and the gold
answers / evidence for evaluation.

Each graph has its own config/dataset/<name>/_base.yaml, so data, artifacts and question sets of
different graphs never mix (see kg_graph/config.py for the keys).

Questions file (jsonl, one per line): qa_id, question, answer (str or list), supporting_subgraph
{factual_edges, image_edges}, ... Entity references are resolved by the source's question_entity().

Evidence = the graph documents (entities) on the gold chain, with the component when it is known:
    image edge          -> (entity, None) with modality image
    factual edge        -> subject and object entities
"""

import os
from typing import Any, Dict, List

from src.dataset.utils import BaseModality, LabelType, DatasetType
from src.utils.file_io import read_json_or_jsonl
from src.dataset.base_dataset import BaseDataset, LabeledQA, Evidence
from src.algorithm.fif.data_structure.kg_graph.config import QUESTIONS_FILE_ENV, kg_config, resolve_questions_file
from src.algorithm.fif.data_structure.kg_graph.sources import get_source


class KGQADataset(BaseDataset):

    NAME: str = ""     # config/dataset/<NAME>/_base.yaml

    def __init__(self, label_type: LabelType = LabelType.COMPONENT) -> None:
        super().__init__()
        self._label_type = label_type
        self._raw_by_qid: Dict[str, Dict[str, Any]] = {}
        return

    def initiate_dataset(self) -> None:
        self._initiate_trivials()
        self._parse_labeled_qas()
        return

    def _initiate_trivials(self) -> None:
        self._global_cfg = kg_config(self.NAME)
        self._dataset_cfg = self._global_cfg
        self._name = self._global_cfg["dataset_name"]
        assert self._name == self.NAME, f"config dataset_name {self._name!r} != {self.NAME!r}"
        self._print_name = self._global_cfg["print_name"]
        self._dataset_type = DatasetType(self._global_cfg["dataset_type"])
        self._dataset_directory = self._global_cfg["data_dir"]
        self._image_components_dir = os.path.join(self._dataset_directory, "images")
        return

    # paths used by the graph builder (kg_graph/fif_loader.py)
    @property
    def kg_source(self) -> str:
        return self._global_cfg["kg_source"]

    @property
    def kg_data_dir(self) -> str:
        return self._dataset_directory

    @property
    def kg_fif_dir(self) -> str:
        return self._global_cfg["fif_dir"]

    @property
    def questions_file(self) -> str:
        return resolve_questions_file(self._global_cfg, os.environ.get(QUESTIONS_FILE_ENV))

    def get_raw_question(self, qid: str) -> Dict[str, Any]:
        return self._raw_by_qid[qid]

    def _parse_labeled_qas(self) -> None:
        to_entity = get_source(self.kg_source).question_entity   # no data needed for id mapping
        self._qid_to_labeled_qa_obj = {}
        for qa in read_json_or_jsonl(self.questions_file):
            qid = qa["qa_id"]
            evidences: List[Evidence] = []
            seen = set()
            sub = qa.get("supporting_subgraph") or {}
            for e in sub.get("image_edges", []) or []:
                name = to_entity(e.get("subject"))
                if name is not None and (name, "image") not in seen:
                    seen.add((name, "image"))
                    evidences.append(Evidence(BaseModality("image"), name, None, None))
            for e in sub.get("factual_edges", []) or []:
                for token in (e.get("subject"), e.get("object")):
                    name = to_entity(token)
                    if name is not None and (name, "text") not in seen:
                        seen.add((name, "text"))
                        evidences.append(Evidence(BaseModality("text"), name, None, None))
            answers = qa["answer"] if isinstance(qa["answer"], list) else [qa["answer"]]
            self._qid_to_labeled_qa_obj[qid] = LabeledQA(
                qid, qa["question"], answers, evidences,
                question_type=f'{qa.get("answer_type", "")}/{qa.get("num_hops", "")}hop',
                concise_answer=qa["answer"] if isinstance(qa["answer"], str) else "; ".join(answers),
            )
            self._raw_by_qid[qid] = qa
        return
