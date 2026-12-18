from __future__ import annotations

from abc import ABC, abstractmethod
import json
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union



from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID
from src.algorithm.fif.data_structure.indexer.client import NodeIndexerClient, TreeIndexerClient
from src.model.embedder.data_structure.input import EncodingInput, EncodingParameters
from src.model.mllm.data_structure.input import APIParameters, GenerationInput, GenerationParameters
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import BaseMLLM, BaseEmbedder









class BaseAgent(ABC):

    DEFAULT_NUM_CANDIDATES:  int = 30
    DEFAULT_NUM_TO_RETRIEVE: int = 10

    def __init__(
        self,
        *,
        llm:                Optional[BaseMLLM] = None,
        embedder:           Optional[BaseEmbedder] = None,
        node_indexer:       Optional[NodeIndexerClient] = None,
        tree_indexer:       Optional[TreeIndexerClient] = None,
        reasoning_effort:   str = "low",
        log_path:           Optional[str] = None,
    ) -> None:

        self._llm: Optional[BaseMLLM] = llm
        self._embedder: Optional[BaseEmbedder] = embedder
        self._node_indexer: Optional[NodeIndexerClient] = node_indexer
        self._tree_indexer: Optional[TreeIndexerClient] = tree_indexer
        self._reasoning_effort: str = reasoning_effort
        self._log_path: Optional[str] = log_path

        return


    def _aggregate_neighbors(self, nodes: List[Node]) -> List[Node]:
        if not nodes:
            return []

        nodes_list = [nodes] if isinstance(nodes, Node) else list(nodes)
        neighbors_map = {}
        for source_node in nodes_list:
            if source_node is None:
                continue
            for neighbor in source_node.get_neighbors():
                nid = neighbor.get_nid()
                if nid not in neighbors_map:
                    neighbors_map[nid] = neighbor

        return list(neighbors_map.values())


    def _embed_query_vector(
        self,
        subtask: Union[str, torch.Tensor],
    ) -> torch.Tensor:

        if isinstance(subtask, torch.Tensor):
            return subtask

        if self._embedder is None:
            raise ValueError("embedder must be provided as an initialized BaseEmbedder instance.")

        enc_input = EncodingInput(
            id          = "subtask_query",
            text        = subtask,
            image_paths = [],
        )
        enc_params = EncodingParameters()
        output, _ = self._embedder.encode_online(enc_input, enc_params)

        if output is None or output.tensors is None or output.tensors.numel() == 0:
            raise ValueError("Embedder returned empty embedding for subtask.")

        if output.tensors.ndim == 1:
            return output.tensors
        return output.tensors[0]


    def _filter_with_node_indexer(
        self,
        neighbors:  List[Node],
        query_vec:  torch.Tensor,
        k:          int,
    ) -> List[Node]:

        if self._node_indexer is None:
            raise ValueError("node_indexer is required for mode='node_indexer'.")

        if not neighbors or k <= 0:
            return []

        nid_to_node = {}
        for neighbor in neighbors:
            nid_to_node[neighbor.get_nid()] = neighbor

        # Faiss GPU backend caps k-selection (typically 2048); avoid overshooting.
        MAX_INDEX_TOP_K = 2048
        requested_top_k = max(k, len(nid_to_node))
        requested_top_k = min(requested_top_k, MAX_INDEX_TOP_K)

        knn_results = self._node_indexer.component_search(query_vec = query_vec, top_k = requested_top_k)

        scored: List[Tuple[Node, float]] = []
        for res in knn_results:
            nid_raw = res.get("nid")

            nid = tuple(nid_raw) if isinstance(nid_raw, list) else nid_raw

            if nid in nid_to_node:
                scored.append((nid_to_node[nid], float(res.get("score", 0.0))))

        scored.sort(key=lambda x: (-x[1], x[0].get_nid()[0], x[0].get_nid()[1]))

        return [neighbor for neighbor, _ in scored[:k]]



    def _filter_with_tree_indexer(
        self,
        neighbors:  List[Node],
        query_vec:  torch.Tensor,
        k:          int,
        depth:      int = 1,
    ) -> List[Node]:

        if self._tree_indexer is None:
            raise ValueError("tree_indexer is required for mode='tree_indexer'.")

        candidate_nids = [neighbor.get_nid() for neighbor in neighbors]

        tree_results = self._tree_indexer.component_search(
            nids            = candidate_nids,
            depth           = depth,
            query_vec_list  = [query_vec],
            top_k           = k,
        )
        ranked_nids = [nid for nid, _ in tree_results]

        if not ranked_nids:
            return neighbors[:k]

        nid_to_node = {neighbor.get_nid(): neighbor for neighbor in neighbors}
        return [nid_to_node[nid] for nid in ranked_nids if nid in nid_to_node]



    def _filter_neighbors_by_vector(
        self,
        *,
        neighbors:      List[Node],
        subtask:        Union[str, torch.Tensor],
        target_indexer: str,
        num_candidates: Optional[int],
    ) -> List[Node]:

        if not neighbors:
            return []

        k = num_candidates if num_candidates is not None else len(neighbors)
        if k <= 0:
            return []

        query_vec = self._embed_query_vector(subtask)

        if target_indexer == "node_indexer":
            return self._filter_with_node_indexer(neighbors, query_vec, k)
        if target_indexer == "tree_indexer":
            return self._filter_with_tree_indexer(neighbors, query_vec, k)

        raise ValueError(f"Unknown target_indexer: {target_indexer}")



    def _call_llm(
        self,
        *,
        prompt_text: str,
        system_prompt: str,
        images: Optional[List[str]] = None,
        cacheable_text_prefix: Optional[str] = None,
    ) -> Tuple[str, Optional[APIUsage]]:

        if self._llm is None:
            raise ValueError("llm must be provided as an initialized BaseMLLM instance.")

        image_paths = images or []

        # Models that natively support cacheable_text_prefix (e.g., Claude)
        # will use it for prompt caching. For all other models, prepend it
        # to text_prompt so the instruction is never silently dropped.
        _CACHEABLE_MODELS = {"claude_sonnet", "claude_haiku"}
        model_name = getattr(self._llm, "_model_name", "")
        if cacheable_text_prefix and model_name not in _CACHEABLE_MODELS:
            prompt_text = cacheable_text_prefix + "\n\n" + prompt_text
            cacheable_text_prefix = None

        gen_input = GenerationInput(
            text_prompt   = prompt_text,
            system_prompt = system_prompt,
            image_paths   = image_paths,
            cacheable_text_prefix = cacheable_text_prefix,
        )
        parameters = GenerationParameters(
            api_parameters = APIParameters(effort = self._reasoning_effort)
        )

        self._log_llm_input(
            prompt_text   = prompt_text,
            system_prompt = system_prompt,
            images        = image_paths,
        )

        raw_text = ""
        api_usage: APIUsage = APIUsage()
        error_msg: str = None
        _RATE_LIMIT_KEYWORDS = ("429", "resource_exhausted", "rate limit", "quota", "too many requests")
        try:
            output, meta = self._llm.infer(gen_input, parameters)
            raw_text = output.text if output is not None else ""
            if meta is not None:
                api_usage = meta.api_usage
        except Exception as e:
            err_str = str(e).lower()
            if any(kw in err_str for kw in _RATE_LIMIT_KEYWORDS):
                raise
            raw_text = ""
            error_msg = str(e)

        self._log_llm_output(
            raw_text   = raw_text,
            error_msg  = error_msg,
        )

        return raw_text, api_usage


    def _log_llm_input(
        self,
        *,
        prompt_text: str,
        system_prompt: str,
        images: List[str],
    ) -> None:

        if not self._log_path:
            return

        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write("\n[LLM CALL INPUT] " + self.__class__.__name__ + "\n")
            # f.write("System Prompt:\n")
            # f.write(system_prompt or "")
            f.write("\n\nPrompt Text:\n")
            f.write(prompt_text or "")
            f.write("\n\nImages:\n")
            f.write(json.dumps(images or [], ensure_ascii=False))
            f.write("\n" + ("-" * 80) + "\n")

        return


    def _log_llm_output(
        self,
        *,
        raw_text: str,
        error_msg: str = None,
    ) -> None:

        if not self._log_path:
            return

        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write("\n[LLM CALL OUTPUT] " + self.__class__.__name__ + "\n")
            f.write("Raw Output:\n")
            f.write(raw_text or "")
            if error_msg:
                f.write(f"\n\nError: {error_msg}")
            f.write("\n" + ("-" * 80) + "\n")

        return
