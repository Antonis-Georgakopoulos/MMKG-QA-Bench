from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node  import Node, Type_NID, Type_DocName
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import Subtask
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage      import TimeUsage
from src.model.mllm.data_structure.output                           import APIUsage



@dataclass
class CandidateGeneratorResult:

    mode:                   str
    parsed_output:          str = ""
    candidate_documents:    List[Tuple[Type_DocName, float]] = field(default_factory=list)
    time:                   TimeUsage = field(default_factory=TimeUsage)
    api_usage:              APIUsage = field(default_factory=APIUsage)

    def to_dict(self) -> Dict[str, Any]:

        return {
            "mode":                 self.mode,
            "candidate_documents":  [[doc, score] for doc, score in self.candidate_documents],
            "parsed_output":        self.parsed_output,
            "time":                 self.time.to_dict(),
            "api_usage":            self.api_usage.to_dict() if self.api_usage else APIUsage().to_dict(),
        }



@dataclass
class ComponentSearcherResult:

    mode:                   str

    selected_components:    List[Tuple[Type_NID, float]] = field(default_factory=list)
    parsed_output:          str = ""
    time:                   TimeUsage = field(default_factory=TimeUsage)
    api_usage:              APIUsage = field(default_factory=APIUsage)

    def to_dict(self) -> Dict[str, Any]:

        return {
            "mode":                 self.mode,
            "selected_components":  [[[fn, cid], score] for (fn, cid), score in self.selected_components],
            "parsed_output":        self.parsed_output,
            "time":                 self.time.to_dict(),
            "api_usage":            self.api_usage.to_dict() if self.api_usage else APIUsage().to_dict(),
        }

    def get_selected_components(self) -> List[Tuple[Type_NID, float]]:
        return list(self.selected_components or [])



@dataclass
class EvaluatorResult:


    updated_subtasks: List[Subtask] = field(default_factory=list)
    next_parameters:        Any = None

    parsed_output:          str = ""

    time:                   TimeUsage = field(default_factory=TimeUsage)
    api_usage:              APIUsage = field(default_factory=APIUsage)

    def to_dict(self) -> Dict[str, Any]:

        return {
            "updated_subtasks":     [subtask.to_dict() for subtask in self.updated_subtasks],
            "next_parameters":      self.next_parameters,
            "parsed_output":        self.parsed_output,
            "time":                 self.time.to_dict(),
            "api_usage":            self.api_usage.to_dict() if self.api_usage else APIUsage().to_dict(),
        }

    def get_next_parameters(self) -> Optional[Dict[str, Any]]:
        return self.next_parameters if isinstance(self.next_parameters, dict) else None

    def get_status(self) -> str:
        for subtask in self.updated_subtasks:
            if isinstance(subtask, Subtask) and subtask.answerability is True:
                return "answerable"
        return "not answerable"



@dataclass
class RetrievalResult:
    """Flattened retrieval outcome for a single tool-use iteration.

    It combines the previously separated ``GradualRetrievalResult`` and
    ``SingleRetrievalResult`` into a single container that tracks one
    retrieval attempt along with its metadata.
    """

    subquery_task: str = ""
    final_status: str = "not answerable"

    candidate_result: CandidateGeneratorResult = field(
        default_factory=lambda: CandidateGeneratorResult(mode="")
    )

    component_result: ComponentSearcherResult = field(
        default_factory=lambda: ComponentSearcherResult(mode="")
    )

    evaluator_result: EvaluatorResult = field(default_factory=EvaluatorResult)



    def __post_init__(self) -> None:
        # Keep final_status in sync with evaluator_result when possible
        status = self.evaluation_status
        if isinstance(status, str) and status:
            self.final_status = status

    @property
    def evaluation_status(self) -> str:
        try:
            status = self.evaluator_result.get_status() if self.evaluator_result else None
        except Exception:
            status = None
        if isinstance(status, str) and status:
            return status
        return self.final_status

    def get_component_result(self) -> ComponentSearcherResult:
        return self.component_result

    def get_candidate_documents(self) -> List[Tuple[str, float]]:
        try:
            return list(self.candidate_result.candidate_documents or [])
        except Exception:
            return []

    def get_selected_components(self) -> List[Tuple[Type_NID, float]]:
        try:
            return list(self.component_result.selected_components or [])
        except Exception:
            return []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subquery_task": self.subquery_task,
            "final_status": self.final_status,
            "candidate_result": self.candidate_result.to_dict(),
            "component_result": self.component_result.to_dict(),
            "evaluator_result": self.evaluator_result.to_dict(),
        }

    def collect_nodes_for_eval(
        self,
        graph: LayeredComponentGraph,
        limit: int = 10,
    ) -> List[Node]:
        """Collect unique nodes from selected components up to a limit."""
        if graph is None or limit <= 0:
            return []

        nodes: List[Node] = []
        seen: Set[Tuple[str, str]] = set()
        for entry in self.get_selected_components():
            try:
                nid, _score = entry
                fn, cid = nid
            except Exception:
                continue
            if (fn, cid) in seen:
                continue
            try:
                node = graph.get_node_by_nid(fn, cid)
            except Exception:
                node = None
            if node is None:
                continue
            seen.add((fn, cid))
            nodes.append(node)
            if len(nodes) >= limit:
                break
        return nodes
