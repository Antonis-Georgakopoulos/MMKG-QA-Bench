from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Node
from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import Subtask, SubtasksList
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result import EvaluatorResult
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.failure_is_feedback.prompts.evaluator import (
    ITERATIVE_RETRIEVAL_EVAL_PROMPT_TEMPLATE,
    ITERATIVE_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE,
    RETRIEVAL_EVALUATOR_SYSTEM_PROMPT,
    INITIAL_RETRIEVAL_EVAL_PROMPT_TEMPLATE,
    INITIAL_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE,
)
from src.algorithm.fif.utils.utils import parse_json_safely
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import BaseMLLM


class RetrievalEvaluator(BaseAgent):
    """
    Prompts an LLM to judge whether retrieved components satisfy the subtask query.
    """

    def __init__(
        self,
        *,
        llm: BaseMLLM,
        reasoning_effort: str = "low",
        component_char_limit: int = 700,
        log_path: Optional[str] = None,
    ) -> None:

        if llm is None:
            raise ValueError("llm must be provided as an initialized BaseMLLM instance.")
        super().__init__(llm=llm, reasoning_effort=reasoning_effort, log_path=log_path)
        self._component_char_limit = int(component_char_limit) if component_char_limit is not None else None
        self._last_time_usage: TimeUsage = TimeUsage()
        self._last_api_usage: Optional[APIUsage] = None


    @property
    def last_time_usage(self) -> TimeUsage:
        return self._last_time_usage


    @property
    def last_api_usage(self) -> Optional[APIUsage]:
        return self._last_api_usage







    def evaluate_initial_retrieval(
        self,
        *,
        original_query:     str,
        subtask_list:    SubtasksList,
        retrieved_nodes:    List[Node],
    ) -> EvaluatorResult:

        """
        Update subtask_plan in-place with answerability judgments based on retrieved nodes and capture answers.
        """

        if subtask_list is None or not subtask_list.has_subtasks():
            self._last_time_usage = TimeUsage()
            self._last_api_usage = None
            return EvaluatorResult()
        if not retrieved_nodes:
            self._last_time_usage = TimeUsage()
            self._last_api_usage = None
            return EvaluatorResult()

        evidence_text, evidence_images = self._serialize_nodes(retrieved_nodes)
        if not evidence_text:
            self._last_time_usage = TimeUsage()
            self._last_api_usage = None
            return EvaluatorResult()

        subtask_lines = self._build_subtask_lines(subtask_list)
        prompt_text = INITIAL_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE.format(
            original_query = original_query or "",
            subtasks       = "\n".join(subtask_lines) if subtask_lines else "[None]",
            evidence       = evidence_text or "[No content]",
        )

        t_llm = time.time()
        raw_text, api_usage = self._call_llm(
            system_prompt   = RETRIEVAL_EVALUATOR_SYSTEM_PROMPT,
            prompt_text     = prompt_text,
            images          = evidence_images,
            cacheable_text_prefix = INITIAL_RETRIEVAL_EVAL_PROMPT_TEMPLATE,
        )
        llm_time = (time.time() - t_llm) * TimeUsage.TIME_MULTIPLIER

        parsed              = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"subtasks": parsed}
        updates_payload     = parsed.get("subtasks") if isinstance(parsed, dict) else None
        self._apply_subtask_updates(subtask_list, updates_payload)
        updated_subtasks = subtask_list.get_subtasks()

        self._last_time_usage = TimeUsage(
            embedding        = 0.0,
            vector_searching = 0.0,
            llm_reasoning    = llm_time,
        )
        self._last_api_usage = api_usage

        return EvaluatorResult(
            updated_subtasks = updated_subtasks,
            next_parameters  = None,
            parsed_output    = raw_text or "",
            time             = self._last_time_usage,
            api_usage        = self._last_api_usage or APIUsage(),
        )

















    def evaluate_iterative_retrieval(
        self,
        *,
        original_query:     str,
        subtask_query:      str,
        plan:               SubtasksList,
        retrieved_nodes:    List[Node],
        candidate_mode:     Optional[str] = None,
        decider_mode:       Optional[str] = None,
    ) -> EvaluatorResult:

        """
        Return evaluator result with updated subtasks and suggested next modes.
        """

        if not retrieved_nodes or self._llm is None:
            self._last_time_usage = TimeUsage()
            self._last_api_usage = None
            return EvaluatorResult(updated_subtasks=[], next_parameters=None, parsed_output="")

        candidates_text, candidates_images = self._serialize_nodes(retrieved_nodes)
        subtask_lines = self._build_subtask_lines(plan) if plan is not None else []
        prompt_text = ITERATIVE_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE.format(
            original_query  = original_query or "",
            subtask_query   = subtask_query or "",
            subtasks        = "\n".join(subtask_lines) if subtask_lines else "[None]",
            candidates      = candidates_text,
            candidate_mode  = candidate_mode or "vector search",
            decider_mode    = decider_mode or "vector search",
        )

        t_llm = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text     = prompt_text,
            system_prompt   = RETRIEVAL_EVALUATOR_SYSTEM_PROMPT,
            images          = candidates_images,
            cacheable_text_prefix = ITERATIVE_RETRIEVAL_EVAL_PROMPT_TEMPLATE,
        )
        llm_time = (time.time() - t_llm) * TimeUsage.TIME_MULTIPLIER

        parsed          = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {}
        status          = self._normalize_status(parsed.get("status", ""))
        cand_mode_next  = self._normalize_candidate_mode(parsed.get("next_candidate_mode"))
        dec_mode_next   = self._normalize_decider_mode(parsed.get("next_decider_mode"))

        status, cand_mode_next, dec_mode_next = self._enforce_gradual_rule(
            status                   = status,
            current_candidate_mode   = candidate_mode,
            current_decider_mode     = decider_mode,
            suggested_candidate_mode = cand_mode_next,
            suggested_decider_mode   = dec_mode_next,
        )

        updates_payload = parsed.get("updated_subtasks") if isinstance(parsed, dict) else None
        updated_subtasks = self._apply_subtask_updates(plan, updates_payload) if plan is not None else []
        if status == "answerable" and (not updated_subtasks):
            updated_subtasks = [Subtask(retrieval_subtask=subtask_query or "", answerability=True)]

        self._last_time_usage = TimeUsage(
            embedding           = 0.0,
            vector_searching    = 0.0,
            llm_reasoning       = llm_time,
        )
        self._last_api_usage    = api_usage if isinstance(api_usage, APIUsage) else None

        return EvaluatorResult(
            updated_subtasks = updated_subtasks,
            next_parameters  = {
                "candidate_mode": cand_mode_next,
                "decider_mode": dec_mode_next,
            },
            parsed_output    = raw_text or "",
            time             = self._last_time_usage,
            api_usage        = self._last_api_usage or APIUsage(),
        )























    @staticmethod
    def _normalize_status(status: object) -> str:
        if isinstance(status, str):
            s = status.strip().lower()
            if s in ("answerable", "not answerable"):
                return s
        return "not answerable"

    @staticmethod
    def _normalize_candidate_mode(mode: Optional[str]) -> Optional[str]:
        if not isinstance(mode, str):
            return None
        m = mode.strip().lower().replace("_", " ")
        if m in ("neighbors", "vector search", "llm reasoning"):
            return m
        return None

    @staticmethod
    def _normalize_decider_mode(mode: Optional[str]) -> Optional[str]:
        if not isinstance(mode, str):
            return None
        m = mode.strip().lower().replace("_", " ")
        if m in ("vector search", "llm reasoning"):
            return m
        return None

    @staticmethod
    def _escalate_candidate_mode(mode: Optional[str]) -> str:
        order = ["neighbors", "vector search", "llm reasoning"]
        normalized = mode or ""
        if normalized not in order:
            return "llm reasoning"
        idx = order.index(normalized)
        if idx + 1 < len(order):
            return order[idx + 1]
        return normalized

    _CANDIDATE_ORDER = ["neighbors", "vector search", "llm reasoning"]
    _DECIDER_ORDER   = ["vector search", "llm reasoning"]

    @classmethod
    def _mode_rank(cls, mode: Optional[str], order: list) -> int:
        m = (mode or "").strip().lower()
        try:
            return order.index(m)
        except ValueError:
            return 0

    def _enforce_gradual_rule(
        self,
        *,
        status: str,
        current_candidate_mode: Optional[str],
        current_decider_mode: Optional[str],
        suggested_candidate_mode: Optional[str],
        suggested_decider_mode: Optional[str],
    ) -> Tuple[str, str, str]:
        cur_cand = self._normalize_candidate_mode(current_candidate_mode) or "vector search"
        cur_dec  = self._normalize_decider_mode(current_decider_mode) or "vector search"
        next_candidate = suggested_candidate_mode or cur_cand
        next_decider   = suggested_decider_mode or cur_dec

        # 1. Enforce monotonicity: never downgrade below current modes
        if self._mode_rank(next_candidate, self._CANDIDATE_ORDER) < self._mode_rank(cur_cand, self._CANDIDATE_ORDER):
            next_candidate = cur_cand
        if self._mode_rank(next_decider, self._DECIDER_ORDER) < self._mode_rank(cur_dec, self._DECIDER_ORDER):
            next_decider = cur_dec

        # 2. If modes haven't escalated at all, force escalation via the paired ladder:
        #    decider to "llm reasoning" first, then escalate candidate
        not_escalated = (
            self._mode_rank(next_candidate, self._CANDIDATE_ORDER) <= self._mode_rank(cur_cand, self._CANDIDATE_ORDER)
            and self._mode_rank(next_decider, self._DECIDER_ORDER) <= self._mode_rank(cur_dec, self._DECIDER_ORDER)
        )
        if not_escalated and status != "answerable":
            if next_decider != "llm reasoning":
                next_decider = "llm reasoning"
            elif next_candidate != "llm reasoning":
                next_candidate = self._escalate_candidate_mode(next_candidate)

        # 3. Terminal: both at max and still not answerable
        if next_decider == "llm reasoning" and next_candidate == "llm reasoning" and status != "answerable":
            status = "not answerable"

        return status, next_candidate, next_decider

    @staticmethod
    def _normalize_answerability(status: object) -> Optional[bool]:
        if isinstance(status, bool):
            return status
        if isinstance(status, str):
            s = status.strip().lower()
            if s == "answerable":
                return True
            if s == "not answerable":
                return False
        return None

    @staticmethod
    def _answerability_to_str(status: Optional[bool]) -> str:
        if status is True:
            return "answerable"
        if status is False:
            return "not answerable"
        return "unknown"


    def _serialize_nodes(
        self,
        nodes: List[Node],
    ) -> Tuple[str, List[str]]:

        """
        Serialize nodes for prompting.
        """
        sections: List[str] = []
        images: List[str] = []
        next_image_idx = 1

        for idx, node in enumerate(nodes):
            nid = node.get_nid()
            sections.append(f"{idx}: ({nid[0]}, {nid[1]})")
            sections.append(f"Modality: {LayeredComponentGraph.get_top_level_modality(nid)}")

            comp: Optional[Component]
            try:
                comp = node.get_component()
            except Exception:
                comp = None

            text_block = "[Component not serializable]"
            if comp is not None:
                try:
                    text, image_paths, next_image_idx = comp.serialize_into_prompt(next_image_idx)
                    if self._component_char_limit is not None and text and len(text) > self._component_char_limit:
                        text = text[: self._component_char_limit].rstrip() + "..."
                    text_block = text or "[No content]"
                    if image_paths:
                        images.extend(image_paths)
                except Exception:
                    text_block = "[Component serialization failed]"

            sections.append(text_block)
            sections.append("")

        return "\n".join(sections), images


    def _build_subtask_lines(
        self,
        plan: SubtasksList
    ) -> List[str]:

        lines: List[str] = []
        for idx, entry in enumerate(plan.get_subtasks(), start=1):
            task_text = entry.retrieval_subtask
            current_status = entry.answerability
            status_label = self._answerability_to_str(current_status)
            status_suffix = f" (current status: {status_label})" if current_status is not None else ""
            lines.append(f"{idx}. {task_text}{status_suffix}")

        return lines


    def _apply_subtask_updates(
        self,
        plan: SubtasksList,
        updates: Any
    ) -> List[Subtask]:

        updated: List[Subtask] = []
        if not isinstance(updates, list):
            return updated

        for entry in updates:
            if not isinstance(entry, dict):
                continue

            idx_val = entry.get("index")
            status_val = self._normalize_answerability(entry.get("status"))
            answer_val = entry.get("answer")

            if status_val is None:
                continue

            try:
                zero_base_idx = int(idx_val) - 1
            except Exception:
                continue

            if zero_base_idx < 0 or zero_base_idx >= len(plan.get_subtasks()):
                continue

            subtask_entry = plan.get_subtasks()[zero_base_idx]
            normalized_answer = answer_val.strip() if isinstance(answer_val, str) else None
            if status_val is not True:
                normalized_answer = None

            subtask_entry.answerability = status_val
            subtask_entry.answer = normalized_answer
            plan.set_subtask_at(zero_base_idx, subtask_entry)
            updated.append(subtask_entry)

        return updated
