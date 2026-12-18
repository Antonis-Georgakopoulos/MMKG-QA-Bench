import json
import time
from typing import List, Tuple, Optional

from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
from src.algorithm.fif.failure_is_feedback.prompts.subquery_planner import (
    SUBTASK_SYSTEM_PROMPT,
    SUBTASK_SPLIT_PROMPT,
    SUBTASK_SPLIT_DYNAMIC_TEMPLATE,
    DYNAMIC_PLAN_PROMPT,
    DYNAMIC_PLAN_DYNAMIC_TEMPLATE,
)
from src.algorithm.fif.utils.utils import parse_json_safely
from src.model.registry import BaseMLLM
from src.model.mllm.data_structure.output import APIUsage
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import Subtask, SubtasksList, SubtaskPrediction
from src.algorithm.fif.failure_is_feedback.data_structure.memory import RetrievalMemory
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph


class SubqueryPlanner(BaseAgent):


    def __init__(
        self,
        *,
        llm:                BaseMLLM,
        reasoning_effort:   str             = "low",
        log_path:           Optional[str]   = None,
    ) -> None:
        if llm is None:
            raise ValueError("llm must be provided as an initialized BaseMLLM instance.")
        super().__init__(llm=llm, reasoning_effort=reasoning_effort, log_path=log_path)



    def initial_split(
        self,
        query: str,
        subtask_list: SubtasksList,
    ) -> SubtaskPrediction:

        prompt_text = SUBTASK_SPLIT_DYNAMIC_TEMPLATE.format(query=query or "")
        t0 = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text     = prompt_text,
            system_prompt   = SUBTASK_SYSTEM_PROMPT,
            images          = [],
            cacheable_text_prefix = SUBTASK_SPLIT_PROMPT,
        )
        llm_time = time.time() - t0
        parsed = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"tasks": parsed}

        tasks = parsed.get("tasks")
        if isinstance(tasks, list) and tasks:
            tasks = [Subtask(retrieval_subtask = str(t)) for t in tasks]
        else:
            tasks = [Subtask(retrieval_subtask = query)] if query else []

        subtask_list.set_subtasks(tasks)

        prediction = SubtaskPrediction(
            retrieval_subtasks=[st.retrieval_subtask for st in tasks],
            parsed_output=json.dumps(parsed, ensure_ascii=False),
            time=TimeUsage(llm_reasoning=llm_time * TimeUsage.TIME_MULTIPLIER),
            api_usage=api_usage if isinstance(api_usage, APIUsage) else APIUsage(),
        )

        return prediction







    def replan(
        self,
        *,
        original_query:  str,
        memory:          RetrievalMemory,
        subtask_list: SubtasksList,
        graph:           LayeredComponentGraph
    ) -> SubtaskPrediction:
        """
        Generate additional subtasks based on retrieval memory and append them to the current plan.
        """
        if memory is not None:
            memory_text, memory_images = memory.serialize_memory_for_replanner(
                original_query = original_query,
                graph          = graph,
            )
        else:
            memory_text, memory_images = "[]", []

        prompt_text = DYNAMIC_PLAN_DYNAMIC_TEMPLATE.format(
            original_query  = original_query or "",
            memory          = memory_text or "[]",
        )
        t0 = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text     = prompt_text,
            system_prompt   = SUBTASK_SYSTEM_PROMPT,
            images          = memory_images or [],
            cacheable_text_prefix = DYNAMIC_PLAN_PROMPT,
        )
        llm_time = time.time() - t0
        parsed = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"tasks": parsed}

        tasks = parsed.get("tasks")
        if isinstance(tasks, list) and tasks:
            new_subtasks = [Subtask(retrieval_subtask=str(t)) for t in tasks]
        else:
            new_subtasks = [Subtask(retrieval_subtask=original_query)] if original_query else []

        subtask_list.subtasks.extend(new_subtasks)
        prediction = SubtaskPrediction(
            retrieval_subtasks=[st.retrieval_subtask for st in new_subtasks],
            parsed_output=json.dumps(parsed, ensure_ascii=False),
            time=TimeUsage(llm_reasoning=llm_time * TimeUsage.TIME_MULTIPLIER),
            api_usage=api_usage if isinstance(api_usage, APIUsage) else APIUsage(),
        )
        return prediction
