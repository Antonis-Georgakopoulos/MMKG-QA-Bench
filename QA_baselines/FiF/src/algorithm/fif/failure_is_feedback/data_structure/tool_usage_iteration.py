from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.algorithm.fif.failure_is_feedback.data_structure.action_decision import ActionDecision
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result import RetrievalResult
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import SubtaskPrediction


@dataclass
class ToolUsageIteration:
    """One iteration of tool usage history.

    It can bundle multiple planner decisions (e.g., retries) with the resulting
    retrieval outcome for the corresponding subquery.
    """

    action_decisions: List[ActionDecision] = field(default_factory = list)

    retrieval_subtask: SubtaskPrediction = field(
        default_factory=lambda: SubtaskPrediction(retrieval_subtasks=[])
    )

    retrieval_result: Optional[RetrievalResult] = field(default_factory = RetrievalResult)



    def __init__(
        self,
        *,
        action_decision: Optional[ActionDecision] = None,
        action_decisions: Optional[List[ActionDecision]] = None,
        retrieval_subtask: Optional[SubtaskPrediction] = None,
        retrieval_result: Optional[RetrievalResult] = None,
    ) -> None:
        self.action_decisions = list(action_decisions) if action_decisions else []
        if action_decision is not None:
            self.action_decisions.append(action_decision)
        self.retrieval_subtask = retrieval_subtask or SubtaskPrediction(retrieval_subtasks=[])
        self.retrieval_result = retrieval_result or RetrievalResult()

    # Compatibility helpers -------------------------------------------------
    def add_action_decision(self, action_decision: Optional[ActionDecision]) -> None:
        if action_decision is None:
            return
        self.action_decisions.append(action_decision)

    def set_action_decision(self, action_decision: Optional[ActionDecision]) -> None:
        """Backward-compatible alias: replace the latest decision."""
        if action_decision is None:
            return
        if self.action_decisions:
            self.action_decisions[-1] = action_decision
        else:
            self.action_decisions.append(action_decision)

    def get_action_decision(self) -> Optional[ActionDecision]:
        """Return the most recent decision (for legacy callers)."""
        if not self.action_decisions:
            return None
        return self.action_decisions[-1]

    def get_action_decisions(self) -> List[ActionDecision]:
        return list(self.action_decisions)

    def set_retrieval_subtask(self, retrieval_subtask: Optional[SubtaskPrediction]) -> None:
        self.retrieval_subtask = retrieval_subtask or SubtaskPrediction(retrieval_subtasks=[])

    def get_retrieval_subtask(self) -> SubtaskPrediction:
        return self.retrieval_subtask

    def set_retrieval_result(self, retrieval_result: Optional[RetrievalResult]) -> None:
        self.retrieval_result = retrieval_result or RetrievalResult()

    def get_retrieval_result(self) -> Optional[RetrievalResult]:
        return self.retrieval_result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_decisions": [ad.to_dict() for ad in self.action_decisions],
            "retrieval_subtask": self.retrieval_subtask.to_dict(),
            "retrieval_result": self.retrieval_result.to_dict() if self.retrieval_result else None,
        }
