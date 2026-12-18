import json
import time
from typing import Any, Dict, List, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.component._component  import Component
from src.algorithm.fif.data_structure.layered_component_graph.graph                 import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node                  import Node, Type_NID
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result                import RetrievalResult
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result                import (
    CandidateGeneratorResult,
    ComponentSearcherResult,
    EvaluatorResult,
)
from src.algorithm.fif.failure_is_feedback.data_structure.memory                          import RetrievalMemory
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks                        import Subtask
from src.algorithm.fif.failure_is_feedback.prompts.reranker                               import (
    RERANK_PROMPT_TEMPLATE,
    RERANK_DYNAMIC_TEMPLATE,
    RERANK_SYSTEM_PROMPT,
)
from src.algorithm.fif.utils.utils                                                  import parse_json_safely
from src.algorithm.fif.failure_is_feedback.agent._base_agent                              import BaseAgent
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage                      import TimeUsage
from src.model.mllm.data_structure.output                                           import APIUsage
from src.model.registry                                                             import BaseMLLM


class Reranker(BaseAgent):

    def __init__(
        self,
        *,
        llm:                    BaseMLLM,
        reasoning_effort:       str             = "low",
        component_char_limit:   int             = 700,
        log_path:               Optional[str]   = None,
    ) -> None:

        if llm is None:
            raise ValueError("llm must be provided as an initialized BaseMLLM instance.")

        super().__init__(llm = llm, reasoning_effort = reasoning_effort, log_path=log_path)
        self._component_char_limit = int(component_char_limit) if component_char_limit is not None else None



    def rerank_nodes(
        self,
        *,
        memory:     RetrievalMemory,
        query:      str,
        graph:      LayeredComponentGraph,
        cut:        Optional[int] = BaseAgent.DEFAULT_NUM_CANDIDATES,
    ) -> RetrievalResult:

        candidates = self._collect_nodes(memory, graph, cut=cut)
        if not candidates:
            return RetrievalResult()

        candidate_text, candidate_images = self._serialize_candidates(candidates)

        prompt_text = RERANK_DYNAMIC_TEMPLATE.format(
            query = query or "",
            top_k = 10,
            candidates = candidate_text,
        )
        instruction = RERANK_PROMPT_TEMPLATE.format(top_k=10)

        t_llm_start = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text = prompt_text,
            system_prompt = RERANK_SYSTEM_PROMPT,
            images = candidate_images,
            cacheable_text_prefix = instruction,
        )
        llm_time = (time.time() - t_llm_start) * TimeUsage.TIME_MULTIPLIER

        parsed              = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"ranking": parsed}
        ranked_with_scores  = self._select_order(parsed, candidates)
        if not ranked_with_scores:
            ranked_with_scores = []
            for idx, node in enumerate(candidates):
                try:
                    nid = node.get_nid()
                except Exception:
                    continue
                ranked_with_scores.append((nid, float(len(candidates) - idx)))

        selected_components = list(ranked_with_scores)
        try:
            parsed_output_str = json.dumps(parsed, ensure_ascii=False) if parsed else raw_text or ""
        except Exception:
            parsed_output_str = raw_text or ""

        candidate_result = CandidateGeneratorResult(
            mode                = "rerank",
            parsed_output       = parsed_output_str,
            candidate_documents = [],
            time                = TimeUsage(),
            api_usage           = APIUsage(),
        )
        component_result = ComponentSearcherResult(
            mode                = "rerank",
            parsed_output       = parsed_output_str,
            selected_components = selected_components,
            time                = TimeUsage(llm_reasoning = llm_time),
            api_usage           = api_usage,
        )
        eval_status = "answerable" if selected_components else "not answerable"
        updated = [Subtask(retrieval_subtask="rerank", answerability=True)] if selected_components else []
        evaluator_result = EvaluatorResult(
            updated_subtasks    = updated,
            next_parameters     = None,
            parsed_output       = "",
            time                = TimeUsage(),
            api_usage           = APIUsage(),
        )

        return RetrievalResult(
            subquery_task      = "rerank",
            final_status       = eval_status,
            candidate_result   = candidate_result,
            component_result   = component_result,
            evaluator_result   = evaluator_result,
        )



    def _collect_nodes(
        self,
        memory: RetrievalMemory,
        graph: LayeredComponentGraph,
        cut: Optional[int] = None,
    ) -> List[Node]:

        seen: set = set()
        nodes: List[Node] = []
        skip_due_to_retry = False

        # First filter steps using retry/search rules.
        filtered_steps: List = []
        for step in reversed(memory.get_steps()):
            if step is None:
                continue

            action_decision = step.get_action_decision()
            action_type = ""
            try:
                action_type = str(action_decision.next_action or "").strip().lower()
            except Exception:
                action_type = ""

            if action_type == "retry":
                if skip_due_to_retry:
                    continue
                skip_due_to_retry = True
            elif action_type == "search":
                if skip_due_to_retry:
                    skip_due_to_retry = False
                    continue
            else:
                if skip_due_to_retry:
                    continue

            filtered_steps.append(step)

        def add_components_from_step(step, component_limit: Optional[int] = None) -> bool:
            """Return True if cut reached."""
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            if retrieval_result is None:
                return False
            selected_components: List[Tuple[Type_NID, float]] = retrieval_result.get_selected_components()
            if component_limit is not None:
                selected_components = selected_components[:component_limit]
            for nid_entry in selected_components:
                nid, score_val = nid_entry
                fn, cid = nid
                nid_key = (fn, cid)
                if nid_key in seen:
                    continue
                node = graph.get_node_by_nid(fn, cid)
                if node is None:
                    continue
                seen.add(nid_key)
                nodes.append(node)
                if cut is not None and len(nodes) >= cut:
                    return True
            return False

        # Pass 1: prioritize steps whose latest attempt uses llm reasoning and has a component score > 0.5
        llm_steps: List = []
        other_steps: List = []
        for step in filtered_steps:
            rr = step.get_retrieval_result() if step is not None else None
            mode_llm = False
            has_high_score = False
            if rr:
                try:
                    mode_llm = str(rr.component_result.mode or "").strip().lower() == "llm reasoning"
                except Exception:
                    mode_llm = False
                try:
                    for nid_entry in rr.get_selected_components():
                        if len(nid_entry) >= 2 and float(nid_entry[1]) > 0.5:
                            has_high_score = True
                            break
                except Exception:
                    has_high_score = False
            if mode_llm and has_high_score:
                llm_steps.append(step)
            else:
                other_steps.append(step)

        for step in llm_steps:
            if add_components_from_step(step):
                return nodes

        # Pass 2: process remaining steps, capping per-attempt components to top 5
        for step in other_steps:
            if add_components_from_step(step, component_limit=5):
                return nodes

        # Pass 3: iterate again in reverse over filtered steps to gather any new ones
        for step in reversed(filtered_steps):
            if add_components_from_step(step):
                return nodes

        return nodes



    def _serialize_candidates(
        self,
        candidates: List[Node],
    ) -> Tuple[str, List[str]]:

        sections: List[str] = []
        all_images: List[str] = []
        next_image_idx = 1

        for idx, node in enumerate(candidates):

            nid = node.get_nid()
            sections.append(f"=== Candidate {idx} : ({nid[0]}, {nid[1]}) ===")
            sections.append(f"Modality: {LayeredComponentGraph.get_top_level_modality(nid)}")

            text_block = "[Component not serializable]"
            comp: Optional[Component]
            try:
                comp = node.get_component()
            except Exception:
                comp = None
            if comp is not None:
                try:
                    text, image_paths, next_image_idx = comp.serialize_into_prompt(next_image_idx)
                    text_block = self._truncate_text(text)
                    if image_paths:
                        all_images.extend(image_paths)
                except Exception:
                    text_block = "[Component serialization failed]"

            sections.append(text_block or "[No content]")
            sections.append("")

        return "\n".join(sections), all_images



    def _truncate_text(self, text: Optional[str]) -> Optional[str]:
        if not text or self._component_char_limit is None:
            return text
        if len(text) <= self._component_char_limit:
            return text
        return text[: self._component_char_limit].rstrip() + "..."



    def _select_order(
        self,
        parsed: Dict[str, Any],
        candidates: List[Node],
    ) -> List[Tuple[Type_NID, float]]:

        candidate_nids = [c.get_nid() for c in candidates]
        index_to_nid = {idx: nid for idx, nid in enumerate(candidate_nids)}

        ranking = parsed.get("ranking")
        ordered: List[Tuple[Type_NID, float]] = []
        if isinstance(ranking, list):
            scored = []
            for item in ranking:
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("index"))
                except Exception:
                    continue
                if idx not in index_to_nid:
                    continue
                try:
                    score = float(item.get("score"))
                except Exception:
                    score = 0.0
                scored.append((score, idx))
            if scored:
                scored.sort(key=lambda x: (-x[0], x[1]))
                for _score, idx in scored:
                    nid = index_to_nid.get(idx)
                    if nid is not None and nid not in ordered:
                        ordered.append((nid, _score))

        if not ordered:
            return [(nid, 0.0) for nid in candidate_nids]

        # Append any missing candidates to preserve completeness
        for nid in candidate_nids:
            if nid not in [n for n, _ in ordered]:
                ordered.append((nid, 0.0))
        return ordered
