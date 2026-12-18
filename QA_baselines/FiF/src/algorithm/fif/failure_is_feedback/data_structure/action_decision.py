from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.model.mllm.data_structure.output import APIUsage


@dataclass
class ActionDecision:
    """
    Container for planner action decisions and their LLM traces.
    """

    action:                 str             = ""
    next_action:            str             = "search"
    retrieval_task:         str             = ""
    anchor:                 Optional[int]   = None
    vector_granularity:     Optional[str]   = None
    target_indexer:         str             = "node_indexer"
    num_candidates:         Optional[int]   = None
    num_to_retrieve:        Optional[int]   = None
    raw_output:             str             = ""

    # New fields for gradual retriever control
    document_search_mode:   str             = "vector search"
    component_search_mode:  str             = "vector search"
    parsed_output:          Dict[str, Any]  = field(default_factory = dict)
    time:                   TimeUsage       = field(default_factory = TimeUsage)
    api_usage:              APIUsage        = field(default_factory = APIUsage)



    @classmethod
    def from_decision(
        cls,
        *,
        normalized:         Dict[str, Any],
        raw_output:         str                        = "",
        parsed_output:      Optional[Dict[str, Any]]   = None,
        num_candidates:     Optional[int]              = None,
        num_to_retrieve:    Optional[int]              = None,
        time:               TimeUsage                  = None,
        api_usage:          APIUsage                   = None,
    ) -> ActionDecision:

        if normalized is None:
            normalized = {}
        if isinstance(time, TimeUsage):
            time_usage = time
        elif isinstance(time, dict):
            time_usage = TimeUsage(
                embedding           = time.get("embedding", 0.0),
                vector_searching    = time.get("vector_searching", 0.0),
                llm_reasoning       = time.get("llm_reasoning", 0.0),
            )
        else:
            time_usage = TimeUsage()

        api_usage_obj = api_usage
        raw_next_action = normalized.get("next_action") or normalized.get("action")
        next_action = raw_next_action if isinstance(raw_next_action, str) else "search"
        next_action = next_action.strip().lower() if isinstance(next_action, str) else "search"
        if next_action not in {"stop", "search", "retry", "replan"}:
            next_action = "search"

        doc_mode = normalized.get("document_search_mode")
        comp_mode = normalized.get("component_search_mode")
        if doc_mode is None:
            doc_mode = "vector search" if next_action == "search" else None
        if comp_mode is None:
            comp_mode = "vector search" if next_action == "search" else None

        anchor_val = normalized.get("anchor")
        try:
            anchor_val = int(anchor_val)
        except Exception:
            anchor_val = None

        vg = normalized.get("vector_granularity")
        vg = vg if vg in {"document", "component", "subcomponent"} else None

        return cls(
            action                  = normalized.get("action") or "",
            next_action             = next_action,
            retrieval_task          = normalized.get("next_retrieval_subtask") or normalized.get("next retrieval subtask") or normalized.get("retrieval_task") or "",
            anchor                  = anchor_val,
            vector_granularity      = vg,
            target_indexer          = normalized.get("target_indexer") or "node_indexer",
            num_candidates          = num_candidates,
            num_to_retrieve         = num_to_retrieve,
            raw_output              = raw_output or "",
            parsed_output           = parsed_output or {},
            time                    = time_usage,
            api_usage               = api_usage_obj,
            document_search_mode    = doc_mode,
            component_search_mode   = comp_mode,
        )



    def to_dict(self) -> Dict[str, Any]:

        return {
            "action":                self.action,
            "next_action":           self.next_action,
            "retrieval_task":        self.retrieval_task,
            "anchor":                self.anchor,
            "vector_granularity":    self.vector_granularity,
            "target_indexer":        self.target_indexer,
            "num_candidates":        self.num_candidates,
            "num_to_retrieve":       self.num_to_retrieve,
            "raw_output":            self.raw_output,
            "document_search_mode":  self.document_search_mode,
            "component_search_mode": self.component_search_mode,
            "parsed_output":         self.parsed_output,
            "time":                  self.time.to_dict(),
            "api_usage":             self.api_usage.to_dict() if self.api_usage is not None else None,
        }
