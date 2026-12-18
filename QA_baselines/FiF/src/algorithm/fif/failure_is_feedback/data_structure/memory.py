
from typing import List, Dict, Any, Optional, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.graph                 import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node                  import Node, Type_NID
from src.algorithm.fif.data_structure.layered_component_graph.component._component  import Component

from src.algorithm.fif.failure_is_feedback.data_structure.subtasks                 import Subtask, SubtasksList
from src.algorithm.fif.failure_is_feedback.data_structure.tool_usage_iteration                            import ToolUsageIteration
from src.algorithm.fif.failure_is_feedback.data_structure.action_decision                 import ActionDecision
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result                import RetrievalResult

from src.model.mllm.data_structure.output                                           import APIUsage
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage                      import TimeUsage




class RetrievalMemory:

    # Agent names used as keys in per-agent usage dictionaries.
    AGENT_SUBQUERY_PLANNER      = "subquery_planner"
    AGENT_ORCHESTRATOR          = "orchestrator"
    AGENT_CANDIDATE_GENERATOR   = "candidate_generator"
    AGENT_COMPONENT_SEARCHER    = "component_searcher"
    AGENT_EVALUATOR             = "evaluator"
    AGENT_RERANKER              = "reranker"

    _AGENT_NAMES = (
        AGENT_SUBQUERY_PLANNER,
        AGENT_ORCHESTRATOR,
        AGENT_CANDIDATE_GENERATOR,
        AGENT_COMPONENT_SEARCHER,
        AGENT_EVALUATOR,
        AGENT_RERANKER,
    )

    def __init__(
        self,
    ) -> None:

        self._original_query:        str                        = None
        self._subtask_list:       SubtasksList             = SubtasksList()
        self._tool_usage_history:    List[ToolUsageIteration]   = []

        self._time_usage:            TimeUsage                  = None
        self._api_usage:             APIUsage                   = None
        self._llm_call_num:          int                        = 0

        # Per-agent usage breakdowns (populated by aggregate_usage).
        self._agent_time:            Dict[str, TimeUsage]       = {}
        self._agent_api:             Dict[str, APIUsage]        = {}
        self._agent_llm_calls:       Dict[str, int]             = {}

        return


    def append_iteration(
        self,
        iteration: ToolUsageIteration,
    ) -> None:
        self._tool_usage_history.append(iteration)

    # Backward-compatible alias
    def append_step(self, step: ToolUsageIteration) -> None:
        self.append_iteration(step)

    def get_iterations(self) -> List[ToolUsageIteration]:
        return self._tool_usage_history

    # Backward-compatible alias
    def get_steps(self) -> List[ToolUsageIteration]:
        return self.get_iterations()

    def get_last_step(self) -> ToolUsageIteration:
        if not self._tool_usage_history:
            return None
        return self._tool_usage_history[-1]

    def set_subtask_list(self, subtask_list: Optional[SubtasksList]) -> None:
        self._subtask_list = subtask_list or SubtasksList()
        return

    def get_subtask_list(self) -> SubtasksList:
        return self._subtask_list

    def get_subtasks(self) -> List[Subtask]:
        return self._subtask_list.get_subtasks()


    def get_serialized_subtasks(self) -> str:
        subtasks = self.get_subtasks()
        if not subtasks:
            return "[]"
        lines = []
        for idx, entry in enumerate(subtasks, start = 1):
            task, status, answer = self._unpack_subtask(entry)
            status_text = self._status_to_str(status)
            answer_suffix = f" | answer: {answer}" if answer else ""
            lines.append(f"[Subtask {idx}] ({status_text}): {task}{answer_suffix}")
        return "\n\n" + "\n".join(lines)


    def get_usage_summary(self) -> Tuple[Optional[TimeUsage], Optional[APIUsage], int]:
        return self._time_usage, self._api_usage, self._llm_call_num

    def get_agent_usage(self) -> Dict[str, Dict[str, Any]]:
        """Return per-agent time, api_usage, and llm_call_num as a serializable dict."""
        result: Dict[str, Dict[str, Any]] = {}
        for name in self._AGENT_NAMES:
            time_obj = self._agent_time.get(name, TimeUsage())
            api_obj = self._agent_api.get(name)
            calls = self._agent_llm_calls.get(name, 0)
            result[name] = {
                "time": time_obj.to_dict(),
                "api_usage": api_obj.to_dict() if api_obj else {},
                "llm_calls": calls,
            }
        return result


    def get_last_step_docnames(self) -> List[str]:
        """
        Return document names referenced by the primary retrieved nodes of the last step.
        """
        docnames: List[str] = []
        seen = set()
        last_step = self.get_last_step()
        if last_step is None:
            return docnames

        retrieval_result = last_step.get_retrieval_result()
        if retrieval_result is None:
            return docnames

        for nid_entry in retrieval_result.get_selected_components():
            try:
                nid, _score = nid_entry
                fn, _cid = nid
            except Exception:
                continue
            if fn in seen:
                continue
            seen.add(fn)
            docnames.append(fn)

        return docnames

    def get_last_answerable_docnames(self) -> List[str]:
        """
        Return docnames from the most recent step marked answerable.
        """
        docnames: List[str] = []
        seen = set()
        for step in reversed(self.get_steps()):
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            if retrieval_result is None:
                continue
            try:
                status = retrieval_result.evaluation_status
            except Exception:
                status = None
            if not isinstance(status, str) or status.strip().lower() != "answerable":
                continue
            for nid_entry in retrieval_result.get_selected_components():
                try:
                    nid, _score = nid_entry
                    fn, _cid = nid
                except Exception:
                    continue
                if fn in seen:
                    continue
                seen.add(fn)
                docnames.append(fn)
            if docnames:
                break
        return docnames

    def collect_selected_components(self) -> List[Tuple[Type_NID, float]]:
        """
        Return ordered, de-duplicated list of selected components across steps (most recent first).
        """
        seen: set = set()
        ordered: List[Tuple[Type_NID, float]] = []

        for step in reversed(self.get_steps()):
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            if retrieval_result is None:
                continue

            components: List[Tuple[Type_NID, float]] = retrieval_result.get_selected_components()
            for idx, entry in enumerate(components):
                try:
                    nid, score_val = entry
                except Exception:
                    continue
                nid_key = tuple(nid) if isinstance(nid, list) else nid
                if nid_key in seen:
                    continue
                seen.add(nid_key)
                score = float(score_val) if score_val is not None else float(len(components) - idx)
                ordered.append((nid_key, score))

        return ordered




    def to_dict(self) -> Dict[str, Any]:
        return {
            "subtasks": self._subtask_list.to_dict(),
            "subtask_plans": [],
            "tool_usage": [step.to_dict() for step in self._tool_usage_history],
        }




    def serialize_memory_for_replanner(
        self,
        *,
        original_query: Optional[str],
        graph: Optional[LayeredComponentGraph],
    ) -> Tuple[str, List[str]]:
        """
        Serialize memory for planning, including selected components and evaluator status with images.
        """
        if original_query:
            self._original_query = original_query

        lines: List[str] = []
        image_paths: List[str] = []
        next_image_idx = 1

        query_text = self._original_query or ""
        lines.append("# Retrieval Memory")
        if query_text:
            lines.append(f"Original Query: {query_text}")

        subtasks = self.get_subtasks()
        lines.append("Current Subtasks:")
        if subtasks:
            for idx, task in enumerate(subtasks, start=1):
                task_text, status, answer = self._unpack_subtask(task)
                status_text = self._status_to_str(status)
                answer_suffix = f" | answer: {answer}" if answer else ""
                lines.append(f"- Subtask {idx} ({status_text}): {task_text}{answer_suffix}")
        else:
            lines.append("- [None]")

        step_count = 0
        for step in self._tool_usage_history:
            if step is None:
                continue
            step_count += 1

            action_decision: ActionDecision = step.get_action_decision()
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            subquery: str = action_decision.retrieval_task if action_decision else ""

            lines.append(f"=== Step {step_count} ===")
            if subquery:
                lines.append(f"Subquery: {subquery}")

            status_val = None
            if retrieval_result:
                try:
                    status_val = retrieval_result.evaluation_status
                except Exception:
                    status_val = None
            lines.append(f"Evaluation: {status_val}" if status_val else "Evaluation: unknown")

            selected = retrieval_result.get_selected_components() if retrieval_result else []

            if selected:
                lines.append("[Selected components]")
                for idx, entry in enumerate(selected):
                    try:
                        (fn, cid), score = entry
                    except Exception:
                        fn, cid, score = ("?", "?", 0.0)

                    node = None
                    if graph is not None:
                        try:
                            node = graph.get_node_by_nid(fn, cid)
                        except Exception:
                            node = None

                    node_text, node_images, next_image_idx = self._serialize_node_for_prompt(
                        node = node,
                        graph = graph,
                        next_image_idx = next_image_idx,
                    )
                    lines.append(f"Candidate {idx}: ({fn}, {cid}) | score={float(score):.4f}")
                    if node_text:
                        lines.append(node_text)
                    if node_images:
                        image_paths.extend(node_images)
                    lines.append("")
            else:
                lines.append("[No selected components]")
                lines.append("")

        if step_count == 0:
            lines.append("[No retrieval steps]")

        return "\n".join(lines).strip(), image_paths




    def serialize_memory_for_action_decider(
        self,
        *,
        original_query: Optional[str],
        graph:          Optional[LayeredComponentGraph],
    ) -> Tuple[str, List[str]]:
        """
        Serialize memory for the action decider, including only the nodes from the last retrieval step
        while keeping other contextual details.
        """
        if original_query:
            self._original_query = original_query

        lines: List[str] = []
        image_paths: List[str] = []
        next_image_idx = 1

        query_text = self._original_query or ""
        lines.append("# Retrieval Memory")
        if query_text:
            lines.append(f"Original Query: {query_text}")

        subtasks = self.get_subtasks()
        lines.append("Current Subtasks:")
        if subtasks:
            for idx, task in enumerate(subtasks, start=1):
                task_text, status, answer = self._unpack_subtask(task)
                status_text = self._status_to_str(status)
                answer_suffix = f" | answer: {answer}" if answer else ""
                lines.append(f"- Subtask {idx} ({status_text}): {task_text}{answer_suffix}")
        else:
            lines.append("- [None]")

        steps = list(self._tool_usage_history)
        if not steps:
            lines.append("[No retrieval steps]")
            return "\n".join(lines).strip(), image_paths

        last_step_idx = len(steps) - 1
        for idx, step in enumerate(steps, start=1):
            if step is None:
                continue

            action_decision: ActionDecision = step.get_action_decision()
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            subquery: str = action_decision.retrieval_task if action_decision else ""

            lines.append(f"=== Step {idx} ===")
            if subquery:
                lines.append(f"Subquery: {subquery}")

            # Show modes used in this step
            if action_decision:
                doc_mode = action_decision.document_search_mode
                comp_mode = action_decision.component_search_mode
                if doc_mode or comp_mode:
                    lines.append(f"Modes: candidate={doc_mode or '?'}, component={comp_mode or '?'}")
                if action_decision.anchor is not None:
                    lines.append(f"Anchor: step {action_decision.anchor}")

            status_val = None
            if retrieval_result:
                try:
                    status_val = retrieval_result.evaluation_status
                except Exception:
                    status_val = None
            lines.append(f"Evaluation: {status_val}" if status_val else "Evaluation: unknown")

            # Show anchor document titles for this step
            anchor_docs = self._get_step_docnames(step)
            if anchor_docs:
                lines.append(f"Anchor documents: {', '.join(anchor_docs[:5])}")

            # Show evaluator's escalation suggestion if status is not answerable
            if retrieval_result and status_val == "not answerable":
                eval_result = retrieval_result.evaluator_result
                if eval_result and eval_result.next_parameters:
                    next_params = eval_result.next_parameters if isinstance(eval_result.next_parameters, dict) else {}
                    sugg_cand = next_params.get("candidate_mode")
                    sugg_dec = next_params.get("decider_mode")
                    if sugg_cand or sugg_dec:
                        lines.append(f"Evaluator escalation suggestion: candidate={sugg_cand or 'unchanged'}, component={sugg_dec or 'unchanged'}")

            is_last_step = (idx - 1) == last_step_idx
            if not is_last_step:
                lines.append("[Selected components omitted for earlier steps]")
                lines.append("")
                continue

            selected = retrieval_result.get_selected_components() if retrieval_result else []
            if selected:
                lines.append("[Selected components]")
                for comp_idx, entry in enumerate(selected):
                    try:
                        (fn, cid), score = entry
                    except Exception:
                        fn, cid, score = ("?", "?", 0.0)

                    node = None
                    if graph is not None:
                        try:
                            node = graph.get_node_by_nid(fn, cid)
                        except Exception:
                            node = None

                    node_text, node_images, next_image_idx = self._serialize_node_for_prompt(
                        node = node,
                        graph = graph,
                        next_image_idx = next_image_idx,
                    )
                    lines.append(f"Candidate {comp_idx}: ({fn}, {cid}) | score={float(score):.4f}")
                    if node_text:
                        lines.append(node_text)
                    if node_images:
                        image_paths.extend(node_images)
                    lines.append("")
            else:
                lines.append("[No selected components]")
                lines.append("")

        return "\n".join(lines).strip(), image_paths




    def aggregate_usage(self) -> None:
        """Aggregate time and API usage across all retrieval steps, both total and per-agent."""
        total_time: TimeUsage = TimeUsage()
        total_api_usage: APIUsage = None

        # Per-agent accumulators
        agent_time: Dict[str, TimeUsage] = {n: TimeUsage() for n in self._AGENT_NAMES}
        agent_api:  Dict[str, Optional[APIUsage]] = {n: None for n in self._AGENT_NAMES}
        agent_llm:  Dict[str, int] = {n: 0 for n in self._AGENT_NAMES}

        def _add_api(name: str, api_usage: Optional[APIUsage]) -> None:
            nonlocal total_api_usage
            if api_usage is None:
                return
            total_api_usage = APIUsage() + api_usage if total_api_usage is None else total_api_usage + api_usage
            cur = agent_api[name]
            agent_api[name] = APIUsage() + api_usage if cur is None else cur + api_usage
            if not self._is_default_api_usage(api_usage):
                self._llm_call_num += 1
                agent_llm[name] += 1

        for step in self._tool_usage_history:
            if step is None:
                continue

            # --- SubqueryPlanner usage (stored in retrieval_subtask) ---
            subtask_pred = step.get_retrieval_subtask()
            if subtask_pred is not None:
                sp_time = getattr(subtask_pred, "time", None)
                sp_api  = getattr(subtask_pred, "api_usage", None)
                if sp_time is not None:
                    total_time += sp_time
                    agent_time[self.AGENT_SUBQUERY_PLANNER] += sp_time
                _add_api(self.AGENT_SUBQUERY_PLANNER, sp_api)

            # --- Orchestrator usage (stored in action_decision) ---
            action_decision: ActionDecision = step.get_action_decision()
            if action_decision:
                total_time += action_decision.time
                agent_time[self.AGENT_ORCHESTRATOR] += action_decision.time
                _add_api(self.AGENT_ORCHESTRATOR, action_decision.api_usage)

            # --- Three-stage pipeline usage (stored in retrieval_result) ---
            retrieval_result: RetrievalResult = step.get_retrieval_result()
            if retrieval_result:
                is_rerank = (
                    getattr(retrieval_result.component_result, "mode", "") == "rerank"
                )

                if is_rerank:
                    # Reranker packs its usage into component_result; attribute to reranker agent.
                    total_time += retrieval_result.candidate_result.time
                    total_time += retrieval_result.component_result.time
                    total_time += retrieval_result.evaluator_result.time
                    agent_time[self.AGENT_RERANKER] += retrieval_result.candidate_result.time
                    agent_time[self.AGENT_RERANKER] += retrieval_result.component_result.time
                    agent_time[self.AGENT_RERANKER] += retrieval_result.evaluator_result.time
                    _add_api(self.AGENT_RERANKER, retrieval_result.candidate_result.api_usage)
                    _add_api(self.AGENT_RERANKER, retrieval_result.component_result.api_usage)
                    _add_api(self.AGENT_RERANKER, retrieval_result.evaluator_result.api_usage)
                else:
                    # Candidate Generator
                    total_time += retrieval_result.candidate_result.time
                    agent_time[self.AGENT_CANDIDATE_GENERATOR] += retrieval_result.candidate_result.time
                    _add_api(self.AGENT_CANDIDATE_GENERATOR, retrieval_result.candidate_result.api_usage)

                    # Component Searcher
                    total_time += retrieval_result.component_result.time
                    agent_time[self.AGENT_COMPONENT_SEARCHER] += retrieval_result.component_result.time
                    _add_api(self.AGENT_COMPONENT_SEARCHER, retrieval_result.component_result.api_usage)

                    # Evaluator
                    total_time += retrieval_result.evaluator_result.time
                    agent_time[self.AGENT_EVALUATOR] += retrieval_result.evaluator_result.time
                    _add_api(self.AGENT_EVALUATOR, retrieval_result.evaluator_result.api_usage)

        self._time_usage = total_time
        self._api_usage = total_api_usage
        self._agent_time = agent_time
        self._agent_api = {k: v for k, v in agent_api.items()}
        self._agent_llm_calls = agent_llm

        return



    def _get_step_docnames(self, step: ToolUsageIteration) -> List[str]:
        """Return unique document names from a step's selected components."""
        docnames: List[str] = []
        seen = set()
        retrieval_result = step.get_retrieval_result()
        if retrieval_result is None:
            return docnames
        for nid_entry in retrieval_result.get_selected_components():
            try:
                nid, _score = nid_entry
                fn, _cid = nid
            except Exception:
                continue
            if fn in seen:
                continue
            seen.add(fn)
            docnames.append(fn)
        return docnames

    def get_last_step_evaluator_suggestion(self) -> Optional[Dict[str, Any]]:
        """Return the evaluator's next_parameters from the last step, if available."""
        last_step = self.get_last_step()
        if last_step is None:
            return None
        retrieval_result = last_step.get_retrieval_result()
        if retrieval_result is None:
            return None
        eval_result = retrieval_result.evaluator_result
        if eval_result is None:
            return None
        return eval_result.next_parameters if isinstance(eval_result.next_parameters, dict) else None

    def _nodes_from_nids(
        self,
        nids:   List[Type_NID],
        graph:  Optional[LayeredComponentGraph],
    ) -> List[Node]:
        results: List[Node] = []
        if graph is None:
            return results
        for nid in nids:
            try:
                fn, cid = nid
            except Exception:
                continue
            try:
                node = graph.get_node_by_nid(fn, cid)
                if node is not None:
                    results.append(node)
            except Exception:
                continue
        return results


    def _serialize_node_for_prompt(
        self,
        *,
        node: Optional[Node],
        graph: Optional[LayeredComponentGraph],
        next_image_idx: int,
    ) -> Tuple[Optional[str], List[str], int]:
        if node is None:
            return None, [], next_image_idx

        try:
            comp: Component = node.get_component()
        except Exception:
            comp = None

        if comp is None:
            return None, [], next_image_idx

        try:
            text, cmp_image_paths, updated_idx = comp.serialize_into_prompt(next_image_idx)
        except Exception:
            return None, [], next_image_idx
        return text, cmp_image_paths, updated_idx



    def __len__(self) -> int:
        return len(self._tool_usage_history)


    @staticmethod
    def _is_default_api_usage(api_usage: APIUsage) -> bool:
        return (
            api_usage.model == ""
            and (api_usage.rate_info is None or not api_usage.rate_info)
            and api_usage.input_tokens == 0
            and api_usage.output_tokens == 0
            and api_usage.cached_input_tokens == 0
            and api_usage.estimated_cost_usd == 0.0
        )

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

    def _normalize_subtask(self, item: Any) -> Subtask:
        if isinstance(item, Subtask):
            return Subtask(
                retrieval_subtask=item.retrieval_subtask,
                answerability=item.answerability,
                answer=item.answer,
            )
        if isinstance(item, (tuple, list)) and item:
            task_text = str(item[0])
            answerability = self._normalize_answerability(item[1]) if len(item) >= 2 else None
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
        return Subtask(retrieval_subtask=str(item))

    @staticmethod
    def _status_to_str(answerability: Optional[bool]) -> str:
        if answerability is True:
            return "answerable"
        if answerability is False:
            return "not answerable"
        return "unknown"

    def _unpack_subtask(self, entry: Any) -> Tuple[str, Optional[bool], Optional[str]]:
        if isinstance(entry, Subtask):
            return entry.retrieval_subtask, entry.answerability, entry.answer
        if isinstance(entry, (tuple, list)) and entry:
            task_text = str(entry[0])
            status = self._normalize_answerability(entry[1]) if len(entry) >= 2 else None
            answer_text = entry[2] if len(entry) >= 3 else None
            if isinstance(answer_text, str):
                answer_text = answer_text.strip() or None
            if status is False:
                answer_text = None
            return task_text, status, answer_text
        return str(entry), None, None

    def _serialize_subtask(self, entry: Any) -> Dict[str, Any]:
        task_text, status, answer_text = self._unpack_subtask(entry)
        return {
            "retrieval_subtask": task_text,
            "answerability": status,
            "answer": answer_text,
        }
