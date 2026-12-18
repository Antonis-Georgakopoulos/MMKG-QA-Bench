"""
REST clients for remote indexer server (uvicorn/FastAPI).
Follows the scheme used by qwen2_5_vl_7b client/server.
"""
from __future__ import annotations

import os
import time
import tempfile
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor
import random
import json

import requests
import torch

from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID, Type_DocName
from src.algorithm.fif.failure_is_feedback.cfg import RetrieverConfig
from src.algorithm.fif.failure_is_feedback.parameters import FIFParameters
from src.algorithm.fif.data_structure.io.artifact_manager import ArtifactManager
from src.dataset.registry import DATASET_REGISTRY
from src.model.embedder.registry import EMBEDDER_REGISTRY
from src.model.mllm.utils.constants import LoadMode
from src.model.embedder.data_structure.input import EncodingInput, EncodingParameters
import src.utils.directory as DirUtils
import src.utils.file_io as IOUtils



Type_Score = float




DEFAULT_HOST_BASE = os.getenv("INDEXER_SERVER_BASE", "http://127.0.0.1").rstrip("/")
DEFAULT_HOST_OVERRIDE = os.getenv("INDEXER_SERVER_HOST")
DEFAULT_PORT = 9000
DEFAULT_TIMEOUT = int(os.getenv("INDEXER_SERVER_TIMEOUT", "120"))
DEFAULT_CONFIG_PATH = os.path.join(
    DirUtils.algorithm_config_dir(),
    "fif",
    "retriever_agentic_naive.yaml",
)
_INDEXER_PORTS_CACHE: Optional[Dict[str, int]] = None

AG_INSTR = (
    "Retrieve passage, table or image (maybe with a caption) that provides an answer to the given query."
)
MODALITY_TO_PROMPT = {
    "text": "Given a question, retrieve text passages that answer the question",
    "table": "Given a question, retrieve table-format texts that answer the question. A table can include an image within a cell.",
    "image": "Given a question, retrieve image-description (or OCR) pairs that answer the question",
}




def _normalize_nid(nid: Any) -> Type_NID:
    
    if isinstance(nid, (list, tuple)) and len(nid) == 2:
        return (nid[0], nid[1])
    
    return nid


def _normalize_edge_nids(nid_field: Any) -> List[Type_NID]:
    """
    Server returns either a single nid [doc, cid] or a list of those.
    Normalize to a list[Type_NID].
    """
    if nid_field is None:
        return []

    if isinstance(nid_field, (list, tuple)) and len(nid_field) == 2 and not isinstance(nid_field[0], (list, tuple)):
        return [_normalize_nid(nid_field)]

    nids: List[Type_NID] = []
    if isinstance(nid_field, (list, tuple)):
        for elem in nid_field:
            nids.append(_normalize_nid(elem))
    else:
        nids.append(_normalize_nid(nid_field))
    return nids


def _register_embedder(factory, name: str) -> None:
    """Register local/remote implementations for known embedders."""
    if name == "mmembed":
        from src.model.embedder.embedders.mmembed.local import MMEmbedLocal
        from src.model.embedder.embedders.mmembed.client import MMEmbedClient
        factory.register(LoadMode.LOCAL, MMEmbedLocal)
        factory.register(LoadMode.REMOTE, MMEmbedClient)
    elif name == "nvembed_v2":
        from src.model.embedder.embedders.nvembed_v2.local import NVEmbedV2Local
        from src.model.embedder.embedders.nvembed_v2.client import NVEmbedV2Client
        factory.register(LoadMode.LOCAL, NVEmbedV2Local)
        factory.register(LoadMode.REMOTE, NVEmbedV2Client)
    elif name == "jinaclipv2":
        from src.model.embedder.embedders.jinaclipv2.local import JinaClipV2Local
        factory.register(LoadMode.LOCAL, JinaClipV2Local)


def _load_indexer_ports() -> Dict[str, int]:
    """Load dataset→port map from config, cached for reuse."""
    global _INDEXER_PORTS_CACHE
    if _INDEXER_PORTS_CACHE is not None:
        return _INDEXER_PORTS_CACHE
    cfg = RetrieverConfig.from_file(DEFAULT_CONFIG_PATH)
    ports = cfg.get("indexer_ports", {}) or {}
    _INDEXER_PORTS_CACHE = {k: int(v) for k, v in ports.items()}
    return _INDEXER_PORTS_CACHE


def _default_host_for_dataset(dataset_name: Optional[str]) -> str:
    if DEFAULT_HOST_OVERRIDE:
        return DEFAULT_HOST_OVERRIDE.rstrip("/")
    try:
        port_map = _load_indexer_ports()
        port = port_map.get(dataset_name, DEFAULT_PORT)
    except Exception:
        port = DEFAULT_PORT
    return f"{DEFAULT_HOST_BASE}:{port}"




class NodeIndexerClient:
    
    """Client wrapper for node-level indexer operations (remote)."""

    def __init__(
        self, 
        host: Optional[str] = None, 
        timeout: Optional[int] = None, 
        dataset_name: Optional[str] = None
    ) -> None:
        
        self._host = (host or _default_host_for_dataset(dataset_name)).rstrip("/")
        self._timeout = timeout or DEFAULT_TIMEOUT
        
        return


    def component_search(
        self, 
        query_vec: torch.Tensor, 
        top_k: int
    ) -> List[Dict[str, Any]]:
        
        url = f"{self._host}/node/knn_search"
        payload = {
            "top_k": int(top_k),
            "query_vec": query_vec.detach().cpu().tolist(),
        }
        resp = requests.post(
            url, 
            json = payload, 
            timeout = self._timeout
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        
        # Normalize NIDs to tuples
        return [{"nid": _normalize_nid(item.get("nid")), "score": float(item.get("score", 0.0))} for item in results]



    def get_nids_list(self) -> List[Type_NID]:
        
        url = f"{self._host}/node/nids"
        resp = requests.get(url, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        
        return [_normalize_nid(nid) for nid in data.get("nids", [])]



class EdgeIndexerClient:
    
    """Client wrapper for edge-level indexer operations (remote)."""

    def __init__(
        self,
        host: Optional[str] = None,
        timeout: Optional[int] = None,
        dataset_name: Optional[str] = None
    ) -> None:

        self._host = (host or _default_host_for_dataset(dataset_name)).rstrip("/")
        self._timeout = timeout or DEFAULT_TIMEOUT

        return

    def edge_search(
        self,
        query_vec: torch.Tensor,
        subquery_vectors: Optional[List[torch.Tensor]] = None,
        top_k: int = 30,
    ) -> List[Dict[str, Any]]:

        url = f"{self._host}/edge/knn_search"
        payload: Dict[str, Any] = {
            "query_vec": query_vec.detach().cpu().tolist(),
            "top_k": int(top_k),
        }
        if subquery_vectors:
            payload["subquery_vectors"] = [vec.detach().cpu().tolist() for vec in subquery_vectors]

        resp = requests.post(
            url,
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])

        normalized: List[Dict[str, Any]] = []
        for item in results:
            nids = _normalize_edge_nids(item.get("nid"))
            score = float(item.get("score", 0.0))
            normalized.append({"nids": nids, "score": score})
        return normalized


class TreeIndexerClient:
    
    """Client wrapper for tree-level indexer operations (remote)."""

    def __init__(
        self, 
        host: Optional[str] = None, 
        timeout: Optional[int] = None, 
        dataset_name: Optional[str] = None
    ) -> None:
        
        self._host = (host or _default_host_for_dataset(dataset_name)).rstrip("/")
        self._timeout = timeout or DEFAULT_TIMEOUT
        
        return


    def component_search(
        self,
        nids: List[Type_NID],
        depth: int,
        query_vec_list: List[torch.Tensor],
        top_k: Optional[int] = None,
    ) -> List[Tuple[Type_NID, float]]:
        
        url = f"{self._host}/tree/knn_search"
        payload = {
            "nids": [list(nid) if isinstance(nid, tuple) else nid for nid in nids],
            "depth": int(depth),
            "query_vec_list": [vec.detach().cpu().tolist() for vec in query_vec_list],
        }
        if top_k is not None:
            payload["top_k"] = int(top_k)

        resp = requests.post(
            url, 
            json = payload, 
            timeout = self._timeout
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        normalized: List[Tuple[Type_NID, Type_Score]] = []
        for item in results:
            nid = _normalize_nid(item.get("nid"))
            score = float(item.get("score", 0.0))
            normalized.append((nid, score))
            
        return normalized



    def full_component_search(
        self, 
        query_vec: torch.Tensor, 
        top_k: int
    ) -> List[Type_NID]:
        
        url = f"{self._host}/tree/full_knn_search"
        payload = {
            "top_k": int(top_k),
            "query_vectors": [query_vec.detach().cpu().tolist()],
        }
        resp = requests.post(
            url, 
            json = payload, 
            timeout = self._timeout
        )
        resp.raise_for_status()
        data = resp.json()
        
        return [_normalize_nid(nid) for nid in data.get("nids", [])]



    def get_node_embeddings(
        self,
        nids: List[Type_NID],
    ) -> Dict[Type_NID, torch.Tensor]:
        """Fetch embedding vectors for a list of component NIDs.

        Returns a dict mapping NID → embedding tensor (1-D).
        NIDs not found in the index are omitted from the result.
        """
        url = f"{self._host}/node/embeddings"
        payload = {
            "nids": [list(nid) if isinstance(nid, tuple) else nid for nid in nids],
        }
        resp = requests.post(url, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        result: Dict[Type_NID, torch.Tensor] = {}
        for item in data.get("results", []):
            nid = _normalize_nid(item.get("nid"))
            emb = item.get("embedding")
            if emb is not None:
                result[nid] = torch.tensor(emb, dtype=torch.float32)
        return result


    def document_search(
        self,
        query_vec: torch.Tensor,
        top_k: int,
        depth: int = 1,
    ) -> List[Tuple[Type_DocName, Type_Score]]:
        """
        Rank documents by aggregating their descendant scores at the given tree depth
        (depth=1 -> components / g=1; depth=2 -> subcomponents / g=2).
        """

        url = f"{self._host}/tree/document_search"
        payload = {
            "top_k": int(top_k),
            "query_vector": query_vec.detach().cpu().tolist(),
            "depth": int(depth),
        }
        resp = requests.post(
            url,
            json=payload,
            timeout=self._timeout,
        )
        
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", []) or []
        normalized: List[Tuple[Type_DocName, Type_Score]] = []
        
        for item in results:
            nid = _normalize_nid(item.get("nid"))
            score = float(item.get("score", 0.0))
            if isinstance(nid, (list, tuple)) and len(nid) == 2:
                docname = nid[0]
            else:
                docname = nid
            normalized.append((docname, score))
            
        return normalized































# ----------------------------
# Simple benchmark harness
# ----------------------------

def _resolve_dataset_and_vector_dim() -> Tuple[str, int]:
    """Load config to get dataset name and embedding dimension."""
    
    cfg = RetrieverConfig.from_file(DEFAULT_CONFIG_PATH)
    dataset_name = cfg["target_dataset"]
    dataset = DATASET_REGISTRY[dataset_name]()
    dataset.initiate_dataset()

    fd, temp_cfg = tempfile.mkstemp(suffix=".yaml")
    os.close(fd)
    cfg.save(temp_cfg)
    try:
        params = FIFParameters(temp_cfg)
    finally:
        try:
            os.remove(temp_cfg)
        except FileNotFoundError:
            pass

    artifacts = ArtifactManager(algorithm_name="fif", dataset=dataset)
    emb_root = os.path.join(artifacts.embeddings_path, params.embedder_model)
    sample_pt = os.path.join(emb_root, "text.pt")
    tens = torch.load(sample_pt, map_location="cpu")
    
    return dataset_name, int(tens.shape[1])


def _bench_knn_node(node_client: NodeIndexerClient, queries: List[torch.Tensor], top_k: int) -> Tuple[List[Any], float]:
    
    t0 = time.perf_counter()
    results = [node_client.component_search(q, top_k=top_k) for q in queries]
    
    return results, time.perf_counter() - t0


def _bench_knn_node_parallel(node_client: NodeIndexerClient, queries: List[torch.Tensor], top_k: int, workers: int) -> Tuple[List[Any], float]:
    t0 = time.perf_counter()
    results: List[Any] = [None] * len(queries)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for idx, q in enumerate(queries):
            futures.append(ex.submit(node_client.component_search, q, top_k))
        for idx, fut in enumerate(futures):
            results[idx] = fut.result()
            
    return results, time.perf_counter() - t0


def _bench_knn_tree(
    tree_client: TreeIndexerClient,
    nids: List[Type_NID],
    queries: List[torch.Tensor],
    depth: int,
    top_k: int,
) -> Tuple[List[Any], Type_Score]:
    
    t0 = time.perf_counter()
    results = [tree_client.component_search(nids=nids, depth=depth, query_vec_list=[q], top_k=top_k) for q in queries]
    
    return results, time.perf_counter() - t0


def _bench_knn_tree_parallel(
    tree_client: TreeIndexerClient,
    nids: List[Type_NID],
    queries: List[torch.Tensor],
    depth: int,
    top_k: int,
    workers: int,
) -> Tuple[List[Any], Type_Score]:
    
    t0 = time.perf_counter()
    results: List[Any] = [None] * len(queries)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for idx, q in enumerate(queries):
            futures.append(ex.submit(tree_client.component_search, nids, depth, [q], top_k))
        for idx, fut in enumerate(futures):
            results[idx] = fut.result()
            
    return results, time.perf_counter() - t0


def _bench_full_knn(
    tree_client: TreeIndexerClient,
    queries: List[torch.Tensor],
    top_k: int,
) -> Tuple[List[Any], Type_Score]:
    
    t0 = time.perf_counter()
    results = [tree_client.full_component_search(query_vec=q, top_k=top_k) for q in queries]
    
    return results, time.perf_counter() - t0


def _bench_full_knn_parallel(
    tree_client: TreeIndexerClient,
    queries: List[torch.Tensor],
    top_k: int,
    workers: int,
) -> Tuple[List[Any], Type_Score]:
    
    t0 = time.perf_counter()
    results: List[Any] = [None] * len(queries)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for idx, q in enumerate(queries):
            futures.append(ex.submit(tree_client.full_component_search, q, top_k))
        for idx, fut in enumerate(futures):
            results[idx] = fut.result()
            
    return results, time.perf_counter() - t0


def _compare_results(seq: List[Any], par: List[Any]) -> bool:
    
    if len(seq) != len(par):
        return False
    for a, b in zip(seq, par):
        if a != b:
            return False
        
    return True


def _compare_tree_full(tree_res: List[Any], full_res: List[Any]) -> bool:
    
    if len(tree_res) != len(full_res):
        return False
    import json
    print(json.dumps(tree_res[0], indent=2))
    print(json.dumps(full_res[0], indent=2))
    for t, f in zip(tree_res, full_res):
        tree_nids = [nid for nid, _ in t]
        if tree_nids != list(f):
            return False
        
    return True


def _build_embedder_from_config(config_path: Optional[str] = None):
    """
    Minimal embedder loader aligned with queryset_embedder usage.
    """
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    cfg = RetrieverConfig.from_file(cfg_path)
    embedder_name = cfg.get_nested("parameters", "embedding_model")
    embedder_gpu = cfg.get_nested("parameters", "embedding_gpu_num", default=None)
    if not embedder_name:
        raise ValueError("embedding_model missing in config.")

    embed_cfg_path = os.path.join(DirUtils.embedder_config_dir(), embedder_name, "_base.yaml")
    embed_cfg = {}
    if os.path.exists(embed_cfg_path):
        embed_cfg = IOUtils.read_yaml(embed_cfg_path)
    load_mode = LoadMode(embed_cfg.get("load_mode", "local"))

    factory_cls = EMBEDDER_REGISTRY[embedder_name]
    factory = factory_cls()
    _register_embedder(factory, embedder_name)

    kwargs = {}
    if embedder_gpu is not None:
        kwargs["cuda_num"] = embedder_gpu

    embedder = factory.create(mode=load_mode, **kwargs)
    embedder.initiate()
    return embedder


def _edge_knn_smoke(
    edge_client: EdgeIndexerClient,
    embedder,
    test_queries: Dict[str, Any],
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """Run a small edge/knn_search smoke test over provided questions."""

    def _encode(text: str, instruction: Optional[str] = None) -> torch.Tensor:
        enc_input = EncodingInput(id="edge_test", instruction=instruction, text=text, image_paths=[])
        enc_params = EncodingParameters(max_length=256)
        output, _ = embedder.encode_online(enc_input, enc_params)
        if output is None or output.tensors is None or output.tensors.numel() == 0:
            raise ValueError("Embedder returned empty embedding.")
        return output.tensors if output.tensors.ndim == 1 else output.tensors[0]

    results: List[Dict[str, Any]] = []
    for qid, payload in test_queries.items():
        q_vec = _encode(payload["question"], instruction=AG_INSTR)
        sub_vecs = []
        for sq in payload.get("subqueries", []):
            modality = sq.get("modality", "text")
            instr = MODALITY_TO_PROMPT.get(modality, MODALITY_TO_PROMPT["text"])
            sub_vecs.append(_encode(sq["subquery"], instruction=instr))
        edge_res = edge_client.edge_search(query_vec=q_vec, subquery_vectors=sub_vecs, top_k=top_k)
        results.append({"qid": qid, "results": edge_res})
    return results


if __name__ == "__main__":
    
    torch.manual_seed(0)
    dataset_name, vector_dim = _resolve_dataset_and_vector_dim()
    top_k = 5
    workers = 50

    TESTING_NUM = 50

    node_client = NodeIndexerClient(dataset_name=dataset_name)
    tree_client = TreeIndexerClient(dataset_name=dataset_name)

    # Prepare queries
    # queries_100 = [torch.randn(vector_dim) for _ in range(TESTING_NUM)]

    # # Node indexer benchmarks
    # node_seq_res, node_seq_time = _bench_knn_node(node_client, queries_100, top_k=top_k)
    # node_par_res, node_par_time = _bench_knn_node_parallel(node_client, queries_100, top_k=top_k, workers=workers)
    # node_match = _compare_results(node_seq_res, node_par_res[:TESTING_NUM])
    # print("[NodeIndexer] sequential time: {:.3f}s ({:.4f}s/query), parallel time: {:.3f}s ({:.4f}s/query), match: {}".format(
    #     node_seq_time, node_seq_time / len(queries_100),
    #     node_par_time, node_par_time / len(queries_100),
    #     node_match
    # ))

    # # Tree indexer benchmarks
    # nids_list = node_client.get_nids_list()
    # # Limit candidate set to a practical subset (~1500 neighbors)
    # # max_cands = min(1500, len(nids_list))
    # max_cands = len(nids_list)
    # nids_sample = random.sample(nids_list, k = max_cands) if len(nids_list) > max_cands else nids_list
    
    # full_seq_res, full_seq_time = _bench_full_knn(tree_client, queries_100, top_k=top_k)
    # full_par_res, full_par_time = _bench_full_knn_parallel(tree_client, queries_100, top_k=top_k, workers=workers)
    # full_match                  = _compare_results(full_seq_res, full_par_res[:TESTING_NUM])
    # print("[FullTreeIndexer] sequential time: {:.3f}s ({:.4f}s/query), parallel time: {:.3f}s ({:.4f}s/query), match: {}".format(
    #     full_seq_time, full_seq_time / len(queries_100),
    #         full_par_time, full_par_time / len(queries_100),
    #         full_match
    #     ))
    
    # tree_seq_res, tree_seq_time = _bench_knn_tree(tree_client, nids_sample, queries_100, depth = 1, top_k = top_k)
    # tree_par_res, tree_par_time = _bench_knn_tree_parallel(
    #     tree_client, 
    #     nids_sample, 
    #     queries_100, 
    #     depth = 1, 
    #     top_k = top_k, 
    #     workers = workers
    # )
    # tree_match = _compare_results(tree_seq_res, tree_par_res[:TESTING_NUM])
    # print("[TreeIndexer] sequential time: {:.3f}s ({:.4f}s/query), parallel time: {:.3f}s ({:.4f}s/query), match: {}".format(
    #     tree_seq_time, tree_seq_time / len(queries_100),
    #     tree_par_time, tree_par_time / len(queries_100),
    #     tree_match
    # ))

    # tree_full_match = _compare_tree_full(tree_seq_res, full_seq_res)
    # print("[Tree vs Full] match on sequential results: {}".format(tree_full_match))

    # Edge k-NN smoke tests using real embeddings (requires embedder + running indexer server)
    EDGE_TEST_QUERIES = {
        "e240f5fe65b39eee70d3576cff88fe5a": {
            "qid": "e240f5fe65b39eee70d3576cff88fe5a",
            "question": "Which film did Ben Piazza appear in first: \"Nightwing\" or the movie that shows half of a woman's face on the poster?",
            "subqueries": [
                {
                    "sqid": "e240f5fe65b39eee70d3576cff88fe5a___1",
                    "subquery": "A table-style filmography or credits list for Ben Piazza that includes the entry for Nightwing and shows the release year or chronological order of that credit",
                    "modality": "table"
                },
                {
                    "sqid": "e240f5fe65b39eee70d3576cff88fe5a___2",
                    "subquery": "An image-plus-caption of the movie that shows half of a woman's face on the poster, with the poster's visible film title and caption indicating that Ben Piazza appeared in that film",
                    "modality": "image"
                }
            ]
        },
        # "18ecd2ac6c0ac69993b92dc4b30137e8": {
        #     "qid": "18ecd2ac6c0ac69993b92dc4b30137e8",
        #     "question": "Which Title(s), in Filmography of Ben Piazza, has the left half of a woman's face on its poster?",
        #     "subqueries": [
        #         {
        #             "sqid": "18ecd2ac6c0ac69993b92dc4b30137e8___1",
        #             "subquery": "A table listing the Title(s) in the Filmography of Ben Piazza with each Title's poster thumbnail or poster image filename",
        #             "modality": "table"
        #         },
        #         {
        #             "sqid": "18ecd2ac6c0ac69993b92dc4b30137e8___2",
        #             "subquery": "A poster image that is the poster for a Title in the Filmography ocf Ben Piazza and that shows the left half of a woman's face on its poster",
        #             "modality": "image"
        #         }
        #     ]
        # },
        # "4ed96e69a31b726165be584f61e9eb54": {
        #     "qid": "4ed96e69a31b726165be584f61e9eb54",
        #     "question": "What league was the club Tuzla City in for the season Dzenis Beganovic played for them in his career?",
        #     "subqueries": [
        #         {
        #             "sqid": "4ed96e69a31b726165be584f61e9eb54___1",
        #             "subquery": "A table row in Dzenis Beganovic's career history that lists the season Dzenis Beganovic played for the club Tuzla City in his career",
        #             "modality": "table"
        #         },
        #         {
        #             "sqid": "4ed96e69a31b726165be584f61e9eb54___2",
        #             "subquery": "A table or infobox row showing the league the club Tuzla City competed in during the season Dzenis Beganovic played for the club Tuzla City in his career",
        #             "modality": "table"
        #         }
        #     ]
        # }
    }

    try:
        embedder = _build_embedder_from_config()
        edge_client = EdgeIndexerClient(dataset_name=dataset_name)
        edge_results = _edge_knn_smoke(edge_client, embedder, EDGE_TEST_QUERIES, top_k=30)
        print(json.dumps(edge_results, indent=2))
    except Exception as exc:
        print(f"[EdgeIndexer] edge/knn_search smoke test skipped or failed: {exc}")

    pass
