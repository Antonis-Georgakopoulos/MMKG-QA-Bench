from __future__ import annotations

import json
import time
from typing import List, Optional, Sequence, Tuple

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID
from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result import ComponentSearcherResult
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.failure_is_feedback.prompts.comp_decider import (
    COMP_DECIDER_PROMPT_TEMPLATE,
    COMP_DECIDER_DYNAMIC_TEMPLATE,
    COMP_DECIDER_SYSTEM_PROMPT,
)
from src.algorithm.fif.utils.utils import parse_json_safely
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import BaseEmbedder, BaseMLLM


class ComponentSearcher(BaseAgent):
    """
    Search and select among candidate components using vector search or LLM reasoning.
    """

    def __init__(
        self,
        *,
        graph: LayeredComponentGraph,
        tree_indexer,
        embedder: BaseEmbedder,
        llm: Optional[BaseMLLM] = None,
        reasoning_effort: str = "low",
        component_char_limit: int = 700,
        log_path: Optional[str] = None,
    ) -> None:
        if graph is None:
            raise ValueError("graph must be provided.")
        if tree_indexer is None:
            raise ValueError("tree_indexer must be provided.")
        if embedder is None:
            raise ValueError("embedder must be provided.")

        super().__init__(
            llm=llm,
            embedder=embedder,
            tree_indexer=tree_indexer,
            reasoning_effort=reasoning_effort,
            log_path=log_path,
        )
        self._graph = graph
        self._component_char_limit = int(component_char_limit) if component_char_limit is not None else None





    def search_among_candidates(
        self,
        *,
        original_query: str,
        subtask_query: str,
        candidate_nids: List[Tuple[Type_NID, float]],
        mode: str,
        vector_granularity: str = "document",
    ) -> ComponentSearcherResult:

        normalized_mode = (mode or "").strip().lower().replace("_", " ")
        normalized_candidates = self._normalize_nids(candidate_nids)
        nids = normalized_candidates
        nodes = self._nodes_from_nids(nids)

        if not nodes:
            return ComponentSearcherResult(
                mode                = normalized_mode,
                selected_components = [],
                time                = TimeUsage(),
            )

        if normalized_mode == "vector search":
            depth_map = {"document": 0, "component": 1, "subcomponent": 2}
            depth = depth_map.get((vector_granularity or "").strip().lower(), 1)
            depth = min(depth, 1)  # component candidates: cap at the subcomponent layer (target g<=2) to avoid an empty subindex
            selected, time_usage = self._vector_select(
                subtask_query = subtask_query,
                nodes       = nodes,
                top_k       = self.DEFAULT_NUM_TO_RETRIEVE,
                vector_granularity = vector_granularity,
                depth = depth,
            )
            return ComponentSearcherResult(
                mode                = normalized_mode,
                selected_components = selected,
                time                = time_usage,
            )

        if normalized_mode == "llm reasoning":
            selected, parsed_output, time_usage, api_usage = self._llm_select(
                original_query = original_query,
                subtask_query  = subtask_query,
                nodes          = nodes,
                vector_granularity = vector_granularity,
            )
            return ComponentSearcherResult(
                mode                = normalized_mode,
                parsed_output       = parsed_output,
                selected_components = selected,
                time                = time_usage,
                api_usage           = api_usage,
            )

        raise ValueError(f"Unknown mode: {mode}")




    def _vector_select(
        self,
        *,
        subtask_query:  str,
        nodes:          List[Node],
        top_k:          int = 10,
        vector_granularity: str = "document",
        depth: int = 1,
    ) -> Tuple[List[Tuple[Type_NID, float]], TimeUsage]:
        embed_time = 0.0
        vector_time = 0.0

        if not nodes or top_k <= 0:
            return [], TimeUsage()

        t0 = time.time()
        # Placeholder: adjust embedding granularity based on vector_granularity
        query_vec = self._embed_query_vector(subtask_query)
        embed_time = (time.time() - t0) * TimeUsage.TIME_MULTIPLIER

        k = min(top_k, len(nodes))
        t1 = time.time()
        ranked_nodes = self._filter_with_tree_indexer(nodes, query_vec, k, depth=depth)
        vector_time = (time.time() - t1) * TimeUsage.TIME_MULTIPLIER

        retrieved: List[Tuple[Type_NID, float]] = []
        for idx, node in enumerate(ranked_nodes):
            try:
                nid = node.get_nid()
            except Exception:
                continue
            score = float(k - idx)
            retrieved.append((nid, score))

        return retrieved, TimeUsage(
            embedding        = embed_time,
            vector_searching = vector_time,
            llm_reasoning    = 0.0,
        )



    def _llm_select(
        self,
        *,
        original_query: str,
        subtask_query: str,
        nodes: List[Node],
        filter_k: int = 30,
        select_k: int = 5,
        vector_granularity: str = "document",
    ) -> Tuple[List[Tuple[Type_NID, float]], str, TimeUsage, Optional[APIUsage]]:
        embed_time  = 0.0
        vector_time = 0.0
        llm_time    = 0.0
        api_usage: Optional[APIUsage] = None

        if not nodes or filter_k <= 0:
            return [], "", TimeUsage(), api_usage

        t0 = time.time()
        query_vec = self._embed_query_vector(subtask_query)
        embed_time = (time.time() - t0) * TimeUsage.TIME_MULTIPLIER

        k = min(filter_k, len(nodes))
        t1 = time.time()
        depth_map = {"document": 0, "component": 1, "subcomponent": 2}
        depth = depth_map.get((vector_granularity or "").strip().lower(), 1)
        depth = min(depth, 1)  # component candidates: cap at the subcomponent layer (target g<=2) to avoid an empty subindex
        filtered_nodes = self._filter_with_tree_indexer(nodes, query_vec, k, depth=depth)
        vector_time = (time.time() - t1) * TimeUsage.TIME_MULTIPLIER

        filtered_nids = [
            (node.get_nid(), float(k - idx))
            for idx, node in enumerate(filtered_nodes)
            if node is not None
        ]

        if not filtered_nodes or self._llm is None:
            retrieved = filtered_nids[:select_k]
            return retrieved, "", TimeUsage(
                embedding           = embed_time,
                vector_searching    = vector_time,
                llm_reasoning       = llm_time,
            ), api_usage

        candidate_text, candidate_images = self._serialize_candidates(filtered_nodes)
        prompt_text = COMP_DECIDER_DYNAMIC_TEMPLATE.format(
            original_query  = original_query or "",
            subtask_query   = subtask_query or "",
            vector_granularity = vector_granularity or "document",
            candidates      = candidate_text,
            max_results     = int(select_k),
        )
        instruction = COMP_DECIDER_PROMPT_TEMPLATE.format(max_results=int(select_k))

        t_llm = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text=prompt_text,
            system_prompt=COMP_DECIDER_SYSTEM_PROMPT,
            images=candidate_images,
            cacheable_text_prefix=instruction,
        )
        llm_time = (time.time() - t_llm) * TimeUsage.TIME_MULTIPLIER

        parsed = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"selection": parsed}
        selected_nids = self._select_nids_from_response(parsed, filtered_nodes, select_k)
        if not selected_nids:
            selected_nids = filtered_nids[:select_k]

        selected_components = selected_nids
        parsed_output = self._stringify_parsed_output(parsed, raw_text)

        return selected_components, parsed_output, TimeUsage(
            embedding        = embed_time,
            vector_searching = vector_time,
            llm_reasoning    = llm_time,
        ), api_usage



    def _nodes_from_nids(self, nids: Sequence[Type_NID]) -> List[Node]:
        nodes: List[Node] = []
        if self._graph is None or not nids:
            return nodes
        for nid in nids:
            try:
                fn, cid = nid
                node = self._graph.get_node_by_nid(fn, cid)
            except Exception:
                node = None
            if node is not None:
                nodes.append(node)
        return nodes



    def _serialize_candidates(
        self,
        candidates: List[Node],
    ) -> Tuple[str, List[str]]:
        sections: List[str] = []
        images: List[str] = []
        next_image_idx = 1

        for idx, node in enumerate(candidates):
            nid = node.get_nid()
            sections.append(f"=== Candidate {idx} : ({nid[0]}, {nid[1]}) ===")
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



    def _select_nids_from_response(
        self,
        parsed: dict,
        candidates: List[Node],
        top_k: int,
    ) -> List[Tuple[Type_NID, float]]:
        if not isinstance(parsed, dict) or not candidates:
            return []

        candidate_nids = [node.get_nid() for node in candidates]
        nid_by_index = {idx: nid for idx, nid in enumerate(candidate_nids)}

        selected: List[Tuple[Type_NID, float]] = []
        seen = set()

        def add_index(val: object, score: Optional[float] = None) -> None:
            try:
                idx = int(val)
            except Exception:
                return
            if idx not in nid_by_index:
                return
            nid = nid_by_index[idx]
            if nid in seen:
                return
            seen.add(nid)
            selected.append((nid, float(score) if score is not None else 0.0))

        def add_nid(nid: object, score: Optional[float] = None) -> None:
            if isinstance(nid, (list, tuple)) and len(nid) == 2:
                tup = (nid[0], nid[1])
            else:
                tup = None
            if tup is None or tup not in candidate_nids or tup in seen:
                return
            seen.add(tup)
            selected.append((tup, float(score) if score is not None else 0.0))

        selection = parsed.get("selection")
        if isinstance(selection, list):
            for item in selection:
                if isinstance(item, dict):
                    score_val = None
                    try:
                        score_val = float(item.get("score"))
                    except Exception:
                        score_val = None
                    if "index" in item:
                        add_index(item.get("index"), score_val)
                    elif "filename" in item and "component_id" in item:
                        add_nid((item.get("filename"), item.get("component_id")), score_val)
                elif isinstance(item, (list, tuple)) and len(item) >= 1:
                    add_index(item[0])
                elif isinstance(item, int):
                    add_index(item)

        if not selected:
            indices = parsed.get("selected_indices") or parsed.get("indices")
            if isinstance(indices, list):
                for val in indices:
                    add_index(val)

        if top_k is not None and top_k > 0:
            selected = selected[:top_k]

        # Fallback scores if none provided
        scored: List[Tuple[Type_NID, float]] = []
        for idx, (nid, score) in enumerate(selected):
            final_score = score if score != 0.0 else float(len(selected) - idx)
            scored.append((nid, final_score))
        return scored



    @staticmethod
    def _normalize_nids(nids: Sequence[Type_NID]) -> List[Type_NID]:

        normalized: List[Type_NID] = []

        if not nids:
            return normalized

        for nid in nids:
            candidate = nid
            if isinstance(candidate, (list, tuple)) and len(candidate) == 2 and isinstance(candidate[0], (list, tuple)):
                candidate = candidate[0]
            if isinstance(candidate, (list, tuple)):
                if len(candidate) == 2 and isinstance(candidate[0], (list, tuple)):
                    candidate = candidate[0]
                if len(candidate) >= 2:
                    normalized.append((candidate[0], candidate[1]))

        return normalized



    @staticmethod
    def _stringify_parsed_output(parsed: Optional[dict], raw_text: str) -> str:
        if isinstance(parsed, dict) and parsed:
            try:
                return json.dumps(parsed, ensure_ascii=False)
            except Exception:
                pass
        return raw_text or ""
