from __future__ import annotations

import time
from typing import List, Optional, Sequence, Set, Tuple

from src.algorithm.fif.data_structure.indexer.client import TreeIndexerClient
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID, Type_DocName
from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
from src.algorithm.fif.failure_is_feedback.data_structure.memory import RetrievalMemory
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result import RetrievalResult
from src.algorithm.fif.failure_is_feedback.prompts.comp_candidate_generator import (
    COMP_CANDIDATE_GENERATOR_PROMPT_TEMPLATE,
    COMP_CANDIDATE_GENERATOR_DYNAMIC_TEMPLATE,
    COMP_CANDIDATE_GENERATOR_SYSTEM_PROMPT,
)
from src.algorithm.fif.utils.utils import parse_json_safely
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import BaseEmbedder, BaseMLLM



class ComponentCandidateGenerator(BaseAgent):
    """
    Generates candidate documents and their components using neighbor traversal,
    vector search, or LLM-guided reranking of search results.
    """

    def __init__(
        self,
        *,
        graph:              LayeredComponentGraph,
        tree_indexer:       Optional[TreeIndexerClient] = None,
        embedder:           Optional[BaseEmbedder]      = None,
        llm:                Optional[BaseMLLM]          = None,
        reasoning_effort:   str                         = "low",
        log_path:           Optional[str]               = None,
    ) -> None:

        if graph is None:
            raise ValueError("graph must be provided as an initialized LayeredComponentGraph instance.")

        super().__init__(
            llm               = llm,
            embedder          = embedder,
            tree_indexer      = tree_indexer,
            reasoning_effort  = reasoning_effort,
            log_path          = log_path,
        )

        self._graph:            LayeredComponentGraph = graph
        self._last_time_usage:  TimeUsage             = TimeUsage()
        self._last_api_usage:   Optional[APIUsage]    = None


    @property
    def last_time_usage(self) -> TimeUsage:
        return self._last_time_usage


    @property
    def last_api_usage(self) -> APIUsage:
        return self._last_api_usage



    def generate_comp_candidates(
        self,
        original_query: str,
        subtask_query:  str,
        document_names: List[str],
        mode:           str,
        memory:         Optional[RetrievalMemory] = None,
        vector_granularity: str = "document",
    ) -> Tuple[List[Tuple[str, float]], List[Tuple[Type_NID, float]]]:

        """
        Generate candidate documents and component NIDs based on the specified mode.
        """

        normalized_mode = (mode or "").strip().lower().replace("_", " ")
        time_usage: TimeUsage = TimeUsage()
        api_usage: Optional[APIUsage] = None

        reused_docs = self._maybe_reuse_from_memory(memory, normalized_mode)
        if reused_docs is not None:
            candidate_docs = reused_docs
            candidate_components = self._components_for_docs(candidate_docs)
            self._last_time_usage = TimeUsage()
            self._last_api_usage = APIUsage()
            return candidate_docs, candidate_components

        if normalized_mode == "neighbors":

            candidate_docs, emb_time, vec_time = self._score_docs(
                docnames   = self._neighbor_documents(document_names),
                query_text = subtask_query,
            )
            time_usage.embedding        += emb_time
            time_usage.vector_searching += vec_time

        elif normalized_mode == "vector search":

            candidate_docs, emb_time, vec_time = self._vector_doc_candidates(
                subtask_query     = subtask_query,
                unique_limit      = 30,
                vector_granularity = vector_granularity,
            )
            time_usage.embedding        += emb_time
            time_usage.vector_searching += vec_time

        elif normalized_mode == "llm reasoning":

            candidate_docs, emb_time, vec_time, llm_time, api_usage = self._llm_reasoned_docs(
                original_query  = original_query,
                subtask_query   =  subtask_query,
                max_candidates  = 30,
                select_k        = 10,
                vector_granularity = vector_granularity,
            )
            time_usage.embedding        += emb_time
            time_usage.vector_searching += vec_time
            time_usage.llm_reasoning    += llm_time

        else:
            raise ValueError(f"Unknown mode: {mode}")

        candidate_components = self._components_for_docs(candidate_docs)

        self._last_time_usage = time_usage
        self._last_api_usage  = api_usage

        return candidate_docs, candidate_components


    def _maybe_reuse_from_memory(
        self,
        memory: Optional[RetrievalMemory],
        normalized_mode: str,
    ) -> Optional[List[Tuple[str, float]]]:
        """
        Reuse candidate documents from the last retrieval step when retrying with the same doc search mode.
        """
        if memory is None:
            return None
        last_step = memory.get_last_step()
        if last_step is None:
            return None
        action_decision = last_step.get_action_decision()
        if action_decision is None:
            return None
        try:
            if str(action_decision.next_action).strip().lower() != "retry":
                return None
        except Exception:
            return None
        action_mode = (action_decision.document_search_mode or "").strip().lower().replace("_", " ")
        if action_mode != normalized_mode:
            return None

        retrieval_result: Optional[RetrievalResult] = last_step.get_retrieval_result()
        if retrieval_result is None:
            return None
        docs = retrieval_result.get_candidate_documents()
        return docs if docs else None


    def _neighbor_documents(
        self,
        document_names: Sequence[str],
    ) -> List[str]:
        """
        Collect neighboring document filenames from the graph given source documents.
        """
        if self._graph is None or not document_names:
            return []

        seen: Set[str] = set()
        neighbors: List[str] = []

        for doc in document_names:
            try:
                root = self._graph.get_rootnode_by_filename(doc)
                neighbor_nids = root.get_neighbor_nids()
            except Exception:
                continue

            for nid in neighbor_nids:
                try:
                    nb_doc = nid[0]
                except Exception:
                    continue
                if nb_doc in seen or nb_doc in document_names:
                    continue
                seen.add(nb_doc)
                neighbors.append(nb_doc)

        return neighbors



    def _vector_doc_candidates(
        self,
        *,
        subtask_query: str,
        unique_limit: int,
        vector_granularity: str = "document",
    ) -> Tuple[List[Tuple[str, float]], float, float]:
        """
        Run a full-tree vector search and return unique top documents.
        """
        embed_time = 0.0
        vector_time = 0.0

        if not subtask_query or self._tree_indexer is None or self._embedder is None:
            return [], embed_time, vector_time

        t0 = time.time()
        query_vec = self._embed_query_vector(subtask_query)
        embed_time = (time.time() - t0) * TimeUsage.TIME_MULTIPLIER

        # Map the vector-scoring granularity to a document-level aggregation depth:
        # g=1 (components) -> depth 1; g=2 (subcomponents) -> depth 2.
        doc_depth = 2 if (vector_granularity or "").strip().lower() == "subcomponent" else 1

        top_k = max(unique_limit * 5, unique_limit)
        t1 = time.time()
        docnames: List[Tuple[Type_DocName, float]] = []
        try:
            ranked_doc_scores = self._tree_indexer.document_search(
                query_vec=query_vec,
                top_k=top_k,
                depth=doc_depth,
            )
            docnames = self._unique_docnames(ranked_doc_scores, unique_limit)
        except Exception:
            docnames = []

        vector_time = (time.time() - t1) * TimeUsage.TIME_MULTIPLIER

        return docnames, embed_time, vector_time



    def _llm_reasoned_docs(
        self,
        *,
        original_query: str,
        subtask_query: str,
        max_candidates: int,
        select_k: int,
        vector_granularity: str = "document",
    ) -> Tuple[List[Tuple[str, float]], float, float, float, APIUsage]:
        """
        Use vector search to get candidate documents, then ask the LLM to pick the best ones.
        """
        candidate_docs, emb_time, vec_time = self._vector_doc_candidates(
            subtask_query=subtask_query,
            unique_limit=max_candidates,
            vector_granularity=vector_granularity,
        )
        if not candidate_docs:
            return [], emb_time, vec_time, 0.0, APIUsage()

        if self._llm is None:
            return candidate_docs[:select_k], emb_time, vec_time, 0.0, APIUsage()

        candidate_text = self._format_candidates_for_prompt(candidate_docs)
        prompt_text = COMP_CANDIDATE_GENERATOR_DYNAMIC_TEMPLATE.format(
            original_query=original_query or "",
            subtask_query=subtask_query or "",
            vector_granularity=vector_granularity or "document",
            candidates=candidate_text,
            max_results=int(select_k),
        )
        instruction = COMP_CANDIDATE_GENERATOR_PROMPT_TEMPLATE.format(max_results=int(select_k))

        t_llm_start = time.time()
        raw_text, api_usage = self._call_llm(
            prompt_text=prompt_text,
            system_prompt=COMP_CANDIDATE_GENERATOR_SYSTEM_PROMPT,
            images=[],
            cacheable_text_prefix=instruction,
        )
        llm_time = (time.time() - t_llm_start) * TimeUsage.TIME_MULTIPLIER

        parsed = parse_json_safely(raw_text) or {}
        if isinstance(parsed, list):
            parsed = {"selection": parsed}
        selected_docs = self._extract_docs_from_response(
            parsed=parsed,
            candidates=candidate_docs,
            top_k=select_k,
        )
        if not selected_docs:
            selected_docs = candidate_docs[:select_k]

        return selected_docs, emb_time, vec_time, llm_time, api_usage



    @staticmethod
    def _format_candidates_for_prompt(documents: Sequence[Tuple[str, float]]) -> str:
        if not documents:
            return "[]"
        return "\n".join(f"{idx}: {name} (score={score:.4f})" for idx, (name, score) in enumerate(documents))



    def _extract_docs_from_response(
        self,
        *,
        parsed: dict,
        candidates: Sequence[Tuple[str, float]],
        top_k: int,
    ) -> List[Tuple[str, float]]:
        """
        Normalize LLM JSON output into a list of document filenames.
        """
        if not candidates or not isinstance(parsed, dict):
            return []

        candidate_map = {doc: score for doc, score in candidates}
        candidate_list = [doc for doc, _score in candidates]
        seen: Set[str] = set()
        selected: List[Tuple[str, float]] = []

        def add_by_index(val: object) -> None:
            try:
                idx = int(val)
            except Exception:
                return
            if 0 <= idx < len(candidate_list):
                doc = candidate_list[idx]
                if doc not in seen:
                    seen.add(doc)
                    selected.append((doc, candidate_map.get(doc, 0.0)))

        def add_by_name(val: object) -> None:
            if not isinstance(val, str):
                return
            if val in candidate_map and val not in seen:
                seen.add(val)
                selected.append((val, candidate_map.get(val, 0.0)))

        for key in ("selected_indices", "indices"):
            indices = parsed.get(key)
            if isinstance(indices, list):
                for item in indices:
                    add_by_index(item)

        for key in ("selected_filenames", "filenames"):
            filenames = parsed.get(key)
            if isinstance(filenames, list):
                for item in filenames:
                    add_by_name(item)

        selection = parsed.get("selection")
        if isinstance(selection, list):
            for item in selection:
                if isinstance(item, dict):
                    if "index" in item:
                        add_by_index(item.get("index"))
                    if "filename" in item:
                        add_by_name(item.get("filename"))
                elif isinstance(item, (list, tuple)) and len(item) >= 1:
                    add_by_index(item[0])
                elif isinstance(item, str):
                    add_by_name(item)

        if top_k is not None and top_k > 0:
            selected = selected[:top_k]

        return selected



    def _unique_docs_from_nids(
        self,
        nids: Sequence[Type_NID],
        limit: int,
    ) -> List[str]:
        seen: Set[str] = set()
        ordered: List[str] = []
        for nid in nids:
            try:
                docname = nid[0]
            except Exception:
                continue
            if docname in seen:
                continue
            seen.add(docname)
            ordered.append(docname)
            if len(ordered) >= limit:
                break
        return ordered

    def _unique_docnames(
        self,
        docnames: Sequence[Tuple[Type_DocName, float]],
        limit: int,
    ) -> List[Tuple[str, float]]:
        seen: Set[str] = set()
        ordered: List[Tuple[str, float]] = []
        for doc, score in docnames:
            if doc in seen:
                continue
            seen.add(doc)
            ordered.append((doc, float(score)))
            if len(ordered) >= limit:
                break
        return ordered



    def _components_for_docs(
        self,
        documents: Sequence[Tuple[str, float]],
    ) -> List[Tuple[Type_NID, float]]:
        """
        Collect top-level component NIDs for the provided documents.
        """
        components: List[Tuple[Type_NID, float]] = []
        seen: Set[Type_NID] = set()

        if self._graph is None:
            return components

        for doc, score in documents:
            try:
                document = self._graph.get_document_by_docname(doc)
                nids = document.get_component_nids()
            except Exception:
                nids = []
            for nid in nids:
                if nid in seen:
                    continue
                seen.add(nid)
                components.append((nid, float(score)))

        return components


    def _score_docs(
        self,
        *,
        docnames: Sequence[str],
        query_text: str,
    ) -> Tuple[List[Tuple[str, float]], float, float]:
        """
        Rank provided documents using the tree indexer's document_search on the query embedding.
        Returns (scored_docs, embed_time, vector_time).
        """
        embed_time = 0.0
        vector_time = 0.0

        if not docnames or not query_text or self._tree_indexer is None or self._embedder is None:
            return [], embed_time, vector_time

        allowed = set(docnames)

        t0 = time.time()
        query_vec = self._embed_query_vector(query_text)
        embed_time = (time.time() - t0) * TimeUsage.TIME_MULTIPLIER

        top_k = max(len(docnames) * 2, len(docnames))
        t1 = time.time()
        try:
            ranked = self._tree_indexer.document_search(query_vec=query_vec, top_k=top_k)
        except Exception:
            ranked = []
        vector_time = (time.time() - t1) * TimeUsage.TIME_MULTIPLIER

        score_map = {doc: float(score) for doc, score in ranked if doc in allowed}
        scored = sorted(score_map.items(), key=lambda x: x[1], reverse=True)

        # Append any missing docs with zero score to preserve coverage.
        for doc in docnames:
            if doc not in score_map:
                scored.append((doc, 0.0))

        return scored, embed_time, vector_time
