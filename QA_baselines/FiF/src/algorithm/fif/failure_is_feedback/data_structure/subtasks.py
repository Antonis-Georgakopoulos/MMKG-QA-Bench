from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from src.model.mllm.data_structure.output import APIUsage
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage




@dataclass
class SubtaskPrediction:
    """Represents a single retrieval subtask prediction."""

    retrieval_subtasks: List[str]

    parsed_output: str = ""
    time:          TimeUsage = field(default_factory = TimeUsage)
    api_usage:     APIUsage  = field(default_factory = APIUsage)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_subtasks": self.retrieval_subtasks,
            "parsed_output":      self.parsed_output,
            "time":               self.time.to_dict(),
            "api_usage":          self.api_usage.to_dict(),
        }



@dataclass
class Subtask:
    """Represents a single retrieval subtask and its evaluation state."""

    retrieval_subtask: str
    answerability: Optional[bool] = None
    answer: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval_subtask": self.retrieval_subtask,
            "answerability": self.answerability,
            "answer": self.answer,
        }

    @staticmethod
    def from_generic(entry: Any) -> Subtask:
        if isinstance(entry, Subtask):
            return entry
        if isinstance(entry, (tuple, list)) and entry:
            task_text = str(entry[0])
            answerability = SubtasksList._normalize_answerability(entry[1]) if len(entry) >= 2 else None
            answer_text = entry[2] if len(entry) >= 3 else None
            if isinstance(answer_text, str):
                answer_text = answer_text.strip() or None
            if answerability is False:
                answer_text = None
            return Subtask(
                retrieval_subtask=task_text,
                answerability=answerability,
                answer=answer_text,
            )
        return Subtask(retrieval_subtask=str(entry))



@dataclass
class SubtasksList:
    """
    Container for subtask planning outputs.

    subtask_plan stores Subtask objects with answerability and optional answers.
    """

    subtasks: List[Subtask] = field(default_factory = list)

    def __post_init__(self) -> None:
        # Normalize input into Subtask objects for consistent downstream handling.
        self.subtasks = [self._normalize_subtask(item) for item in (self.subtasks or [])]

    @staticmethod
    def _normalize_answerability(value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "answerable":
                return True
            if normalized == "not answerable":
                return False
        return None

    @classmethod
    def _normalize_subtask(cls, item: Any) -> Subtask:
        if isinstance(item, Subtask):
            return Subtask(
                retrieval_subtask=item.retrieval_subtask,
                answerability=item.answerability,
                answer=item.answer,
            )
        if isinstance(item, (tuple, list)) and item:
            task_text = str(item[0])
            answerability = cls._normalize_answerability(item[1]) if len(item) >= 2 else None
            answer_text = item[2] if len(item) >= 3 else None
            if isinstance(answer_text, str):
                answer_text = answer_text.strip() or None
            if answerability is False:
                answer_text = None
            return Subtask(
                retrieval_subtask=task_text,
                answerability=answerability,
                answer=answer_text,
            )
        task_text = str(item)
        return Subtask(retrieval_subtask=task_text)

    @property
    def subtask_plan(self) -> List[Subtask]:
        """Alias for backward compatibility with existing attribute checks."""
        return self.subtasks

    @subtask_plan.setter
    def subtask_plan(self, value: List[Any]) -> None:
        self.subtasks = [self._normalize_subtask(item) for item in (value or [])]

    def get_subtasks(self) -> List[Subtask]:
        return self.subtasks

    def has_subtasks(self) -> bool:
        return bool(self.subtasks)

    def set_subtasks(self, items: List[Any]) -> None:
        self.subtasks = [self._normalize_subtask(item) for item in (items or [])]

    def set_subtask_at(self, index: int, item: Any) -> None:
        if index < 0 or index >= len(self.subtasks):
            return
        self.subtasks[index] = self._normalize_subtask(item)

    def serialize_for_prompt(
        self,
        current_index: Optional[int] = None
    ) -> str:

        if not self.subtasks:
            return "[None]"
        lines: List[str] = []
        for idx, entry in enumerate(self.subtasks, start=1):
            status_label = "unknown"
            answerability = None
            answer_text = None
            if isinstance(entry, Subtask):
                task_text = entry.retrieval_subtask
                answerability = entry.answerability
                answer_text = entry.answer
            elif isinstance(entry, (tuple, list)) and entry:
                task_text = str(entry[0])
                answerability = self._normalize_answerability(entry[1]) if len(entry) >= 2 else None
                if len(entry) >= 3:
                    raw_answer = entry[2]
                    if isinstance(raw_answer, str):
                        answer_text = raw_answer.strip() or None
            else:
                task_text = str(entry)

            if answerability is True:
                status_label = "answerable"
            elif answerability is False:
                status_label = "not answerable"

            current_marker = " [current]" if current_index is not None and current_index == (idx - 1) else ""
            answer_suffix = f" | answer: {answer_text}" if answer_text else ""
            lines.append(f"{idx}. ({status_label}) {task_text}{answer_suffix}{current_marker}")

        return "\n".join(lines)

    def serialize_target_subtasks(self, current_index: Optional[int]) -> str:
        if current_index is None:
            return self.serialize_for_prompt(None)
        if not self.has_subtasks():
            return "[None]"
        filtered = self.get_subtasks()[current_index + 1 :]
        if not filtered:
            return "[None]"
        return SubtasksList(subtasks=filtered).serialize_for_prompt(None)

    def slice_from(self, start_index: int) -> "SubtasksList":
        if start_index is None or start_index < 0:
            return SubtasksList(subtasks=self.get_subtasks())
        return SubtasksList(subtasks=self.get_subtasks()[start_index:])

    def _is_answerable_entry(self, entry: Any) -> bool:
        status = None
        if isinstance(entry, Subtask):
            status = entry.answerability
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            status = entry[1]
        normalized = self._normalize_answerability(status)
        return bool(normalized)

    def last_answerable_index(self) -> Optional[int]:
        for idx in range(len(self.subtasks) - 1, -1, -1):
            if self._is_answerable_entry(self.subtasks[idx]):
                return idx
        return None

    def next_unanswerable_index(self, start: int = 0) -> Optional[int]:
        if not self.has_subtasks():
            return None
        for idx in range(max(0, start), len(self.subtasks)):
            if not self._is_answerable_entry(self.subtasks[idx]):
                return idx
        return None

    def has_unanswerable(self) -> bool:
        return self.next_unanswerable_index(0) is not None

    @staticmethod
    def get_subtask_text(subtask_entry: Any) -> str:
        if isinstance(subtask_entry, Subtask):
            return subtask_entry.retrieval_subtask
        if isinstance(subtask_entry, (tuple, list)) and subtask_entry:
            return str(subtask_entry[0])
        return str(subtask_entry)

    def extract_subtask_texts(self) -> List[str]:
        if not self.has_subtasks():
            return []
        return [self.get_subtask_text(item) for item in self.get_subtasks()]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subtasks": [subtask.to_dict() for subtask in self.subtasks],
        }
