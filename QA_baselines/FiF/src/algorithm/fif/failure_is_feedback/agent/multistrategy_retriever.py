



from __future__ import annotations

from typing import List, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.graph                 import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node                  import Node, Type_NID
from src.algorithm.fif.data_structure.indexer.client                                import TreeIndexerClient
from src.algorithm.fif.failure_is_feedback.agent.comp_candidate_generator            import ComponentCandidateGenerator
from src.algorithm.fif.failure_is_feedback.agent.comp_decider                        import ComponentSearcher
from src.algorithm.fif.failure_is_feedback.agent.evaluator                           import RetrievalEvaluator
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result           import RetrievalResult
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result            import CandidateGeneratorResult, ComponentSearcherResult, EvaluatorResult
from src.algorithm.fif.failure_is_feedback.data_structure.memory                     import RetrievalMemory
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks           import SubtasksList
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry                                                             import BaseEmbedder, BaseMLLM


class MultiStrategyRetriever:
    """
    Iteratively retrieves components using candidate generation, component selection, and evaluation.
    """

    def __init__(
        self,
        *,
        graph:                  LayeredComponentGraph,
        tree_indexer:           TreeIndexerClient,
        embedder:               BaseEmbedder,
        llm:                    BaseMLLM,
        reasoning_effort:       str           = "low",
        component_char_limit:   int           = 700,
        log_path:               Optional[str] = None,
    ) -> None:

        self._graph = graph
        self._candidate_generator = ComponentCandidateGenerator(
            graph            = graph,
            tree_indexer     = tree_indexer,
            embedder         = embedder,
            llm              = llm,
            reasoning_effort = reasoning_effort,
            log_path         = log_path,
        )
        self._component_searcher = ComponentSearcher(
            graph                = graph,
            tree_indexer         = tree_indexer,
            embedder             = embedder,
            llm                  = llm,
            reasoning_effort     = reasoning_effort,
            component_char_limit = component_char_limit,
            log_path             = log_path,
        )
        self._evaluator = RetrievalEvaluator(
            llm                  = llm,
            reasoning_effort     = reasoning_effort,
            component_char_limit = component_char_limit,
            log_path             = log_path,
        )



    def multistrategy_retrieval(
        self,
        *,
        original_query:             str,
        subquery_task:              str,
        memory:                     Optional[RetrievalMemory],
        subtask_list:            Optional[SubtasksList],
        max_iters:                  int = 3,
        initial_candidate_mode:     str = "vector search",
        initial_decider_mode:       str = "vector search",
        anchor_document_names:      Optional[List[str]] = None,
        vector_granularity:         str = "document",
    ) -> RetrievalResult:

        """
        Perform a single retrieval attempt; progressive traversal is handled by the caller.
        """
        candidate_mode = self._normalize_candidate_mode(initial_candidate_mode)
        decider_mode = self._normalize_decider_mode(initial_decider_mode)

        result = self.single_retrieval(
            original_query   = original_query,
            subquery_task    = subquery_task,
            candidate_mode   = candidate_mode,
            decider_mode     = decider_mode,
            memory           = memory,
            previous_attempt = None,
            subtask_list  = subtask_list,
            anchor_document_names = anchor_document_names,
            vector_granularity     = vector_granularity,
        )
        return result



    def single_retrieval(
        self,
        *,
        original_query:     str,
        subquery_task:      str,
        memory:             Optional[RetrievalMemory],
        subtask_list:    Optional[SubtasksList],
        candidate_mode:     str,
        decider_mode:       str,
        previous_attempt:   Optional[RetrievalResult] = None,
        anchor_document_names: Optional[List[str]] = None,
        vector_granularity: str = "document",
    ) -> RetrievalResult:
        """
        One pass of candidate generation, component selection, and evaluation.
        """
        prev_mode = None
        prev_candidate_docs: List[Tuple[str, float]] = []
        if previous_attempt is not None:
            try:
                prev_mode = previous_attempt.candidate_result.mode
            except Exception:
                prev_mode = None
            try:
                prev_candidate_docs = list(previous_attempt.candidate_result.candidate_documents or [])
            except Exception:
                prev_candidate_docs = []

        reuse_candidates = prev_mode == candidate_mode and bool(prev_candidate_docs)

        if anchor_document_names:
            current_docnames = list(anchor_document_names)
        else:
            current_docnames = memory.get_last_answerable_docnames() if memory is not None else []


        # (A) Candidate generator
        # Input: mode
        # Output: parsed_output
        # Output: candidate documents
        if reuse_candidates:
            candidate_documents = prev_candidate_docs
            candidate_components = self._candidate_generator._components_for_docs(candidate_documents)
            candidate_time: TimeUsage = TimeUsage()
            candidate_api:  APIUsage  = APIUsage()
            # Keep generator state coherent with reused values.
            self._candidate_generator._last_time_usage = candidate_time
            self._candidate_generator._last_api_usage = candidate_api
        else:
            candidate_documents, candidate_components = self._candidate_generator.generate_comp_candidates(
                original_query      = original_query,
                subtask_query       = subquery_task,
                document_names      = current_docnames,
                mode                = candidate_mode,
                memory              = memory,
                vector_granularity  = vector_granularity,
            )
            candidate_time: TimeUsage = self._candidate_generator.last_time_usage
            candidate_api: APIUsage   = self._candidate_generator.last_api_usage


        # (B) Component searcher / Decider
        # Input: mode
        # Output: parsed_output
        # Output: selected components
        decider_output = self._component_searcher.search_among_candidates(
            original_query  = original_query,
            subtask_query   = subquery_task,
            candidate_nids  = candidate_components,
            mode            = decider_mode,
            vector_granularity = vector_granularity,
        )
        selected_components: List[Tuple[Type_NID, float]] = list(decider_output.selected_components)
        selected_nodes:      List[Node] = self._nodes_from_nids(selected_components)
        decider_time:        TimeUsage  = decider_output.time
        decider_api:         APIUsage   = decider_output.api_usage


        # (C) Retrieval Evaluator
        # Output: parsed_output
        # Output: evaluation status
        # Output: Next parameters
        eval_result = self._evaluator.evaluate_iterative_retrieval(
            original_query  = original_query,
            subtask_query   = subquery_task,
            plan            = subtask_list,
            retrieved_nodes = selected_nodes,
            candidate_mode  = candidate_mode,
            decider_mode    = decider_mode,
        )
        evaluator_time: TimeUsage = self._evaluator.last_time_usage
        evaluator_api: APIUsage   = self._evaluator.last_api_usage

        next_params = eval_result.get_next_parameters() or {}

        candidate_result = CandidateGeneratorResult(
            mode                = candidate_mode,
            parsed_output       = self._safe_json_string(self._candidate_generator.last_api_usage.__dict__ if candidate_api else {}),
            candidate_documents = candidate_documents,
            time                = candidate_time,
            api_usage           = candidate_api or APIUsage(),
        )
        component_result = ComponentSearcherResult(
            mode                = decider_mode,
            parsed_output       = decider_output.parsed_output,
            selected_components = selected_components,
            time                = decider_time,
            api_usage           = decider_api or APIUsage(),
        )
        evaluator_result = EvaluatorResult(
            updated_subtasks   = eval_result.updated_subtasks,
            next_parameters    = next_params,
            parsed_output      = eval_result.parsed_output,
            time               = evaluator_time,
            api_usage          = evaluator_api or APIUsage(),
        )

        return RetrievalResult(
            subquery_task      = subquery_task or "",
            final_status       = evaluator_result.get_status(),
            candidate_result   = candidate_result,
            component_result   = component_result,
            evaluator_result   = evaluator_result,
        )



    def _nodes_from_nids(self, nids: List[Tuple[Type_NID, float]]) -> List[Node]:

        nodes: List[Node] = []
        if not nids or self._graph is None:
            return nodes
        for nid, _score in nids:
            try:
                fn, cid = nid
                node = self._graph.get_node_by_nid(fn, cid)
            except Exception:
                node = None
            if node is not None:
                nodes.append(node)

        return nodes

    @staticmethod
    def _normalize_candidate_mode(mode: Optional[str]) -> str:

        m = (mode or "").strip().lower().replace("_", " ")
        if m not in ("neighbors", "vector search", "llm reasoning"):
            return "vector search"

        return m

    @staticmethod
    def _normalize_decider_mode(mode: Optional[str]) -> str:

        m = (mode or "").strip().lower().replace("_", " ")
        if m not in ("vector search", "llm reasoning"):
            return "vector search"

        return m

    def _next_candidate_mode(self, current: str, suggested: Optional[str]) -> str:

        if suggested in ("neighbors", "vector search", "llm reasoning"):
            return suggested
        # escalate toward more thorough search
        order = ["neighbors", "vector search", "llm reasoning"]
        current_norm = self._normalize_candidate_mode(current)
        if current_norm not in order:
            return "llm reasoning"
        idx = order.index(current_norm)
        if idx + 1 < len(order):
            return order[idx + 1]

        return current_norm

    def _next_decider_mode(self, current: str, suggested: Optional[str]) -> str:

        if suggested in ("vector search", "llm reasoning"):
            return suggested
        current_norm = self._normalize_decider_mode(current)
        if current_norm == "vector search":
            return "llm reasoning"

        return current_norm

    @staticmethod
    def _safe_json_string(obj: Optional[dict]) -> str:
        try:
            import json
            return json.dumps(obj or {}, ensure_ascii=False)
        except Exception:
            return ""
