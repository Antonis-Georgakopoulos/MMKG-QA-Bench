import time
from typing import Any, Dict, Optional, Tuple, List

from src.algorithm.fif.failure_is_feedback.prompts.orchestrator import (
    ACTION_DECIDER_SYSTEM_PROMPT,
    ACTION_DECISION_PROMPT_ALL_TEMPLATE,
    ACTION_DECISION_DYNAMIC_TEMPLATE,
)
from src.algorithm.fif.utils.utils import parse_json_safely
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import BaseMLLM
from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
from src.algorithm.fif.failure_is_feedback.data_structure.action_decision import ActionDecision
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import SubtasksList
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.failure_is_feedback.data_structure.memory import RetrievalMemory
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph


class Orchestrator(BaseAgent):

    """
    LLM-based planner that decides the next retrieval action.
    """


    def __init__(
        self,
        *,
        llm: BaseMLLM = None,
        reasoning_effort: str = "low",
        log_path: Optional[str] = None,
    ) -> None:
        if llm is None:
            raise ValueError("llm must be provided as an initialized BaseMLLM instance.")

        super().__init__(
            llm=llm,
            reasoning_effort=reasoning_effort,
            log_path=log_path,
        )

    def decide_next_action(
        self,
        *,
        original_query: str,
        subtask_list: SubtasksList,
        memory: RetrievalMemory,
        graph: LayeredComponentGraph
    ) -> ActionDecision:

        memory_text, memory_images = memory.serialize_memory_for_action_decider(
            original_query = original_query,
            graph          = graph,
        ) if memory is not None else ("[]", [])

        last_step_docs              = memory.get_last_step_docnames() if memory is not None else []
        neighbor_docs               = self._gather_neighbor_docs(last_step_docs, graph)
        neighbor_docs_text          = self._format_neighbor_docs(neighbor_docs)
        serialized_subtasks         = subtask_list.serialize_for_prompt()

        prompt_text = ACTION_DECISION_DYNAMIC_TEMPLATE.format(
            query                       = original_query,
            serialized_subtasks         = serialized_subtasks,
            serialized_memory           = memory_text,
            neighbor_docs               = neighbor_docs_text,
        )

        t_llm_start = time.time()
        decision, raw_text, api_usage = self._run_planner(
            prompt_text, images=memory_images,
            cacheable_text_prefix=ACTION_DECISION_PROMPT_ALL_TEMPLATE,
        )
        llm_time = (time.time() - t_llm_start) * TimeUsage.TIME_MULTIPLIER

        normalized_action_decision = self._normalize_decision(decision)
        action_decision = ActionDecision.from_decision(
            normalized      = normalized_action_decision,
            raw_output      = raw_text,
            parsed_output   = decision,
            num_candidates  = BaseAgent.DEFAULT_NUM_CANDIDATES,
            num_to_retrieve = BaseAgent.DEFAULT_NUM_TO_RETRIEVE,
            time            = TimeUsage(llm_reasoning = llm_time),
            api_usage       = api_usage,
        )

        return action_decision



    def _run_planner(
        self,
        prompt_text: str,
        images: Optional[list] = None,
        cacheable_text_prefix: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str, Optional[APIUsage]]:

        raw_text, api_usage = self._call_llm(
            prompt_text=prompt_text,
            system_prompt=ACTION_DECIDER_SYSTEM_PROMPT,
            images=images or [],
            cacheable_text_prefix=cacheable_text_prefix,
        )

        parsed = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {}
        return parsed, raw_text, api_usage


    def _normalize_decision(
        self,
        decision: Dict[str, Any],
    ) -> Dict[str, Any]:

        action_block = decision.get("action") if isinstance(decision, dict) else None
        candidate_dicts = [action_block, decision]

        def _get_first(keys: List[str]) -> Any:
            for src in candidate_dicts:
                if not isinstance(src, dict):
                    continue
                for key in keys:
                    if key in src and src.get(key) is not None:
                        return src.get(key)
            return None

        def _to_int(val: Any) -> Optional[int]:
            if val is None:
                return None
            try:
                return int(val)
            except Exception:
                return None

        raw_next_action = _get_first(["next_action"])
        if isinstance(raw_next_action, str):
            normalized_next_action = raw_next_action.strip().lower()
        else:
            normalized_next_action = None
        if normalized_next_action not in {"stop", "search", "retry", "replan"}:
            normalized_next_action = "search"

        next_retrieval_subtask = _get_first([
            "next_retrieval_subtask",
            "next retrieval subtask",
            "retrieval_task",
        ]) or ""

        document_search_mode = _get_first([
            "document_search_mode",
            "document search mode",
        ])
        component_search_mode = _get_first([
            "component_search_mode",
            "component search mode",
        ])
        vector_granularity = _get_first([
            "vector_granularity",
            "vector granularity",
        ])

        anchor = _get_first(["anchor"])
        try:
            anchor = int(anchor)
        except Exception:
            anchor = None

        if normalized_next_action == "search":
            document_search_mode = document_search_mode or "vector search"
            component_search_mode = component_search_mode or "vector search"
            if vector_granularity not in {"document", "component", "subcomponent"}:
                vector_granularity = "document"
        else:
            vector_granularity = None

        num_candidates = _to_int(_get_first(["num_candidates"]))
        num_to_retrieve = _to_int(_get_first(["num_to_retrieve"]))

        return {
            "next_action":             normalized_next_action,
            "next_retrieval_subtask":  next_retrieval_subtask,
            "document_search_mode":    document_search_mode,
            "component_search_mode":   component_search_mode,
            "anchor":                  anchor,
            "vector_granularity":      vector_granularity,
            "num_candidates":          num_candidates,
            "num_to_retrieve":         num_to_retrieve,
        }


    def _gather_neighbor_docs(
        self,
        docnames: List[str],
        graph: Optional[LayeredComponentGraph],
    ) -> List[str]:
        """
        From document names, collect neighboring document names via graph root node neighbors.
        """
        neighbors: List[str] = []
        if graph is None or not docnames:
            return neighbors

        seen = set()
        for doc in docnames:
            try:
                root_node = graph.get_rootnode_by_filename(doc)
            except Exception:
                root_node = None
            if root_node is None:
                continue
            try:
                neighbor_nids = root_node.get_neighbor_nids()
            except Exception:
                neighbor_nids = []
            for nb in neighbor_nids:
                try:
                    nb_doc = nb[0]
                except Exception:
                    continue
                if nb_doc == doc or nb_doc in seen:
                    continue
                seen.add(nb_doc)
                neighbors.append(nb_doc)

        return neighbors


    @staticmethod
    def _format_neighbor_docs(docnames: List[str]) -> str:
        if not docnames:
            return "[]"
        return "\n".join(f"- {name}" for name in docnames)
