# FastAPI/uvicorn server for indexer RPC, following the Qwen2.5-VL pattern.
from __future__ import annotations

import argparse
import os
import tempfile
import threading
import logging
from typing import List, Optional, Tuple, Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.algorithm.fif.data_structure.indexer.edge_indexer.local import EdgeIndexer
from src.algorithm.fif.data_structure.indexer.node_indexer.local import NodeIndexer
from src.algorithm.fif.data_structure.indexer.tree_indexer.local import TreeIndexer
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.subgraph import LayeredComponentSubgraph
from src.algorithm.fif.data_structure.io.artifact_manager import ArtifactManager
from src.algorithm.fif.failure_is_feedback.cfg import RetrieverConfig
from src.algorithm.fif.failure_is_feedback.parameters import FIFParameters
from src.algorithm.fif.utils.constants import LCGLayer
from src.dataset.registry import DATASET_REGISTRY, BaseDataset
import src.utils.directory as DirUtils
import src.utils.file_io as IOUtils


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("IndexerServer")

DEFAULT_INDEXER_PORT = 9000


class NodeKnnRequest(BaseModel):
    query_vec: List[float]
    top_k: int = 10


class TreeKnnRequest(BaseModel):
    nids: List[List[Any]]
    depth: int = 1
    query_vec_list: List[List[float]]
    top_k: Optional[int] = None


class TreeFullKnnRequest(BaseModel):
    query_vectors: List[List[float]]
    top_k: int = 10


class DocumentSearchRequest(BaseModel):
    query_vector: List[float]
    top_k: int = 10
    depth: int = 1


class NodeEmbeddingsRequest(BaseModel):
    nids: List[List[Any]]


class EdgeKnnRequest(BaseModel):
    query_vec: List[float]
    subquery_vectors: Optional[List[List[float]]] = None
    top_k: int = 30


class InitiateResponse(BaseModel):
    status: str
    dataset: str
    embedder: str


def parse_arguments():
    parser = argparse.ArgumentParser(description="FiF indexer server")

    # Minimal overrides required for indexer initialization
    parser.add_argument("--run_name",           type = str, help="Name for this run")
    parser.add_argument("--target_dataset",     type = str, help="Target dataset name")
    parser.add_argument("--embedding_model",    type = str, help="Embedding model name")
    parser.add_argument("--index_gpu_num",      type = int, help="GPU number for index")
    parser.add_argument("--host",               type = str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port",               type = int, default=9000, help="Server port")

    args = parser.parse_args()
    return args


class IndexerServer:
    """FastAPI server that hosts node and tree indexers for remote clients."""

    def __init__(self, args: Optional[argparse.Namespace] = None) -> None:
        self._algorithm_name:       str = "fif"

        self._target_dataset_name:  Optional[str] = None
        self._dataset:              Optional[BaseDataset] = None

        self._artifacts_manager:    Optional[ArtifactManager] = None
        self._parameters:           Optional[FIFParameters] = None
        self._cfg:                  Optional[RetrieverConfig] = None

        self._lcg:                  Optional[LayeredComponentGraph] = None
        self._node_indexers:        Optional[List[NodeIndexer]] = None
        self._edge_indexer:         Optional[EdgeIndexer] = None
        self._tree_indexer:         Optional[TreeIndexer] = None
        self._subimage_indexer:     Optional[NodeIndexer] = None   # image-only search, see full_search_image_slots

        # Concurrency control for GPU-heavy ops:
        #   - Single uvicorn worker (see run()).
        #   - limit_concurrency=None to avoid request rejections.
        #   - Locks to serialize FAISS/tree usage across requests.
        self._node_lock = threading.Lock()
        self._edge_lock = threading.Lock()
        self._tree_lock = threading.Lock()

        self._args = args
        self._host = getattr(args, "host", "0.0.0.0")
        self._port = getattr(args, "port", DEFAULT_INDEXER_PORT)

        self._initialize()
        self._port = self._resolve_port_for_dataset(self._target_dataset_name, self._port)

        self._app = FastAPI(title="FiF Indexer Server")
        self._register_routes()
        
        return



    def _register_routes(self) -> None:
        
        
        @self._app.post("/initiate")
        def initiate() -> dict:
            try:
                if self._node_indexers is None:
                    # Defensive: re-init if needed
                    self._initialize()
                response = InitiateResponse(
                    status="initialized",
                    dataset=self._dataset.name if self._dataset else "",
                    embedder=self._parameters.embedder_model if self._parameters else "",
                )
                return response.model_dump()
            except Exception as e:
                logger.error(f"Failed to initialize indexers: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.post("/node/knn_search")
        def node_knn(req: NodeKnnRequest) -> dict:
            if self._node_indexers is None:
                raise HTTPException(status_code=400, detail="Indexers not initialized.")
            try:
                node_indexer = self._node_indexers[LCGLayer.COMP.value]
                q_vec = torch.tensor(req.query_vec, dtype=torch.float32)
                with self._node_lock:
                    results = node_indexer.knn_search(query_vec=q_vec, top_k=req.top_k)
                normalized = []
                for item in results:
                    nid_raw = item.get("nid")
                    nid = list(nid_raw) if isinstance(nid_raw, tuple) else nid_raw
                    normalized.append({"nid": nid, "score": float(item.get("score", 0.0))})
                return {"results": normalized}
            except Exception as e:
                logger.error(f"node.knn_search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.get("/node/nids")
        def node_nids() -> dict:
            if self._node_indexers is None:
                raise HTTPException(status_code=400, detail="Indexers not initialized.")
            node_indexer = self._node_indexers[LCGLayer.COMP.value]
            with self._node_lock:
                if node_indexer._nid2idx is None:
                    return {"nids": []}
                nids = [list(nid) if isinstance(nid, tuple) else nid for nid in node_indexer._nid2idx.keys()]
            return {"nids": nids}


        @self._app.post("/node/embeddings")
        def node_embeddings(req: NodeEmbeddingsRequest) -> dict:
            if self._node_indexers is None:
                raise HTTPException(status_code=400, detail="Indexers not initialized.")
            try:
                node_indexer = self._node_indexers[LCGLayer.COMP.value]
                embeddings = node_indexer.get_embeddings()
                results = []
                with self._node_lock:
                    for nid_raw in req.nids:
                        nid = tuple(nid_raw) if isinstance(nid_raw, list) else nid_raw
                        try:
                            row_idx = node_indexer.get_vector_idx_for_nid(nid)
                            vec = embeddings[row_idx].detach().cpu().tolist()
                            results.append({"nid": list(nid_raw), "embedding": vec})
                        except KeyError:
                            results.append({"nid": list(nid_raw), "embedding": None})
                return {"results": results}
            except Exception as e:
                logger.error(f"node.embeddings failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.post("/tree/knn_search")
        def tree_knn(req: TreeKnnRequest) -> dict:
            if self._tree_indexer is None:
                raise HTTPException(status_code=400, detail="Tree indexer not initialized.")
            
            nids            = [tuple(nid) if isinstance(nid, list) else nid for nid in req.nids]
            query_vec_list  = [torch.tensor(vec, dtype=torch.float32) for vec in req.query_vec_list]
            k = req.top_k if req.top_k is not None else (len(nids) if len(nids) > 0 else 1)
            
            try:
                with self._tree_lock:
                    self._tree_indexer.build_index(nids, depth = req.depth)
                    self._tree_indexer.compute_subquery_scores(query_vec_list)
                    ranked_nids = self._tree_indexer.rank_nodes(k)
                    results     = []
                    for nid in ranked_nids:
                        try:
                            score = float(self._tree_indexer.score_node(nid))
                        except Exception:
                            score = 0.0
                        results.append({"nid": list(nid) if isinstance(nid, tuple) else nid, "score": score})
                    return {"results": results}
                
            except Exception as e:
                logger.error(f"tree.knn_search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.post("/tree/full_knn_search")
        def tree_full_knn(req: TreeFullKnnRequest) -> dict:
            if self._node_indexers is None:
                raise HTTPException(status_code=400, detail="Indexers not initialized.")
            if len(req.query_vectors) != 1:
                raise HTTPException(status_code=400, detail="Only a single query vector is supported.")
            try:
                subcomp_indexer = self._node_indexers[LCGLayer.SUBCOMP.value]
                q_vec = torch.tensor(req.query_vectors[0], dtype=torch.float32)
                with self._node_lock:
                    subcomp_results = subcomp_indexer.knn_search(query_vec=q_vec, top_k=2048)

                ordered_comp_nids = []
                seen = set()
                for item in subcomp_results:
                    raw_nid = item.get("nid")
                    subcomp_nid = tuple(raw_nid) if isinstance(raw_nid, list) else raw_nid
                    comp_nid = LayeredComponentGraph.comp_nid_by_subcomp_nid(subcomp_nid)
                    if comp_nid in seen:
                        continue
                    seen.add(comp_nid)
                    ordered_comp_nids.append(list(comp_nid) if isinstance(comp_nid, tuple) else comp_nid)
                    if len(ordered_comp_nids) >= req.top_k:
                        break

                # Reserve slots for images from an image-only search (off unless full_search_image_slots > 0).
                slots = min(int(getattr(self._parameters, "full_search_image_slots", 0)), req.top_k)
                if self._subimage_indexer is not None and slots > 0:
                    with self._node_lock:
                        img_results = self._subimage_indexer.knn_search(query_vec=q_vec, top_k=slots * 4)
                    image_comps = []
                    for item in img_results:
                        raw_nid = item.get("nid")
                        comp = list(LayeredComponentGraph.comp_nid_by_subcomp_nid(
                            tuple(raw_nid) if isinstance(raw_nid, list) else raw_nid))
                        if comp not in image_comps:
                            image_comps.append(comp)
                        if len(image_comps) >= slots:
                            break
                    others = [n for n in ordered_comp_nids if n not in image_comps]
                    ordered_comp_nids = others[: req.top_k - len(image_comps)] + image_comps

                return {"nids": ordered_comp_nids}
            except Exception as e:
                logger.error(f"tree.full_knn_search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.post("/tree/document_search")
        def tree_document_search(req: DocumentSearchRequest) -> dict:
            
            if self._tree_indexer is None:
                raise HTTPException(status_code = 400, detail = "Tree indexer not initialized.")
            # try:
                
            q_vec = torch.tensor(req.query_vector, dtype = torch.float32)
            with self._tree_lock:
                
                doc_nids = list(self._tree_indexer._nid2idx_doc.keys()) if self._tree_indexer._nid2idx_doc else []  # type: ignore[attr-defined]
                
                self._tree_indexer.build_index(doc_nids, depth = req.depth)
                self._tree_indexer.compute_subquery_scores([q_vec])
                ranked = self._tree_indexer.rank_nodes(req.top_k)
                results = []
                
                for nid in ranked:
                    try:
                        score = float(self._tree_indexer.score_node(nid))
                    except Exception:
                        score = 0.0
                    results.append({"nid": list(nid) if isinstance(nid, tuple) else nid, "score": score})
                    
            return {"results": results}
            
            # except Exception as e:
            #     logger.error(f"tree.document_search failed: {e}")
            #     raise HTTPException(status_code=500, detail=str(e))


        @self._app.post("/edge/knn_search")
        def edge_knn(req: EdgeKnnRequest) -> dict:
            
            if self._edge_indexer is None or self._node_indexers is None or self._lcg is None:
                raise HTTPException(status_code=400, detail="Indexers not initialized.")

            try:
                k_ret = int(req.top_k) if req.top_k is not None else 30
                beam_width = k_ret

                query_vec = torch.tensor(req.query_vec, dtype=torch.float32)
                subquery_vectors = [torch.tensor(vec, dtype=torch.float32) for vec in (req.subquery_vectors or [])]
                if not subquery_vectors:
                    subquery_vectors = [query_vec]

                with self._edge_lock:
                    # 1) initial subcomponent k-NN
                    subcomp_indexer = self._node_indexers[LCGLayer.SUBCOMP.value]
                    with self._node_lock:
                        initial_knn = subcomp_indexer.knn_search(query_vec = query_vec, top_k = 2048)

                    # 2) distinct parent component NIDs in original order, truncated to beam width
                    comp_candidates = []
                    seen = set()
                    for item in initial_knn:
                        raw_nid = item.get("nid")
                        subcomp_nid = tuple(raw_nid) if isinstance(raw_nid, list) else raw_nid
                        comp_nid = LayeredComponentGraph.comp_nid_by_subcomp_nid(subcomp_nid)
                        if comp_nid in seen:
                            continue
                        seen.add(comp_nid)
                        comp_candidates.append(comp_nid)
                        if beam_width and len(comp_candidates) >= beam_width:
                            break

                    # 3) extract edges
                    subgraph = LayeredComponentSubgraph(
                        graph               = self._lcg,
                        component_nid_list  = comp_candidates,
                    )
                    hop_mode = "1_hop"
                    subgraph.extract_edges(hop_mode)
                    subgraph_comp_nids = subgraph.get_top_level_nids_list()

                    # 4) build subindex + GPU subquery scores
                    self._edge_indexer.build_index(subgraph_comp_nids, self._lcg)
                    self._edge_indexer.compute_subquery_scores(subquery_vectors)

                    # 5) CPU late interaction scoring
                    edge_list = subgraph.get_retrieval_units_list()
                    scored = []
                    for e_pair in edge_list:
                        if len(e_pair) == 1:
                            nodes, sc = self._edge_indexer.score_node((tuple(e_pair[0]),))
                        elif len(e_pair) == 2:
                            nodes, sc = self._edge_indexer.score_edge([tuple(e_pair[0]), tuple(e_pair[1])])
                        else:
                            raise ValueError(f"Invalid edge pair: {e_pair}")
                        scored.append({"edge": nodes, "score": sc})

                    # 6) in-edge reranking
                    unique_map = {}
                    for item in scored:
                        edge_key = frozenset(item["edge"])
                        if edge_key not in unique_map or item["score"] > unique_map[edge_key]["score"]:
                            unique_map[edge_key] = item
                    scored = list(unique_map.values())
                    scored.sort(key=lambda x: x["score"], reverse=True)
                    top_edges = scored[:k_ret] if len(scored) > k_ret else scored

                    relevancy_cache = {}
                    comp_embs = self._node_indexers[LCGLayer.COMP.value].get_embeddings()
                    query_for_rerank = query_vec.to(comp_embs.device, dtype=comp_embs.dtype)

                    def get_relevancy(nid):
                        if nid in relevancy_cache:
                            return relevancy_cache[nid]
                        idxer = self._node_indexers[LCGLayer.COMP.value]
                        try:
                            row_idx = idxer.get_vector_idx_for_nid(nid)
                        except KeyError:
                            logger.warning("[edge.knn_search] Missing nid %s in component index", nid)
                            relevancy_cache[nid] = 0.0
                            return 0.0
                        node_vec = comp_embs[row_idx, :]
                        score = float(torch.dot(node_vec, query_for_rerank).item())
                        relevancy_cache[nid] = score
                        return score

                    for item in top_edges:
                        if len(item["edge"]) > 1:
                            item["edge"] = sorted(item["edge"], key = lambda n: get_relevancy(n), reverse = True)

                normalized = []
                for item in top_edges:
                    nid_payload = [list(nid) if isinstance(nid, tuple) else nid for nid in item.get("edge", [])]
                    if len(nid_payload) == 1:
                        nid_value = nid_payload[0]
                    else:
                        nid_value = nid_payload
                    normalized.append({"nid": nid_value, "score": float(item.get("score", 0.0))})

                return {"results": normalized}

            except Exception as e:
                logger.error(f"edge.knn_search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))


        @self._app.get("/health")
        def health() -> dict:
            return {
                "status": "healthy",
                "indexers_ready": self._node_indexers is not None,
                "tree_ready": self._tree_indexer is not None,
            }



    def _resolve_port_for_dataset(self, dataset_name: Optional[str], fallback: int) -> int:
        
        """Return dataset-specific port from config if present; otherwise use fallback."""
        
        try:
            port_map = self._cfg.get("indexer_ports", {}) if self._cfg else {}
            mapped = port_map.get(dataset_name)
            return int(mapped) if mapped is not None else fallback
        except Exception as exc:
            logger.warning(f"Failed to resolve port from config ({exc}); using fallback {fallback}")
            return fallback
    
        return


    def _initialize(self) -> None:
        
        # Load config and merge with argparse arguments
        
        default_config_path = os.path.join(
            DirUtils.algorithm_config_dir(),
            self._algorithm_name,
            "retriever_agentic_naive.yaml",
        )
        self._cfg = RetrieverConfig.from_file(default_config_path)
        self._cfg += self._args

        # Extract values needed for setup
        self._target_dataset_name = self._cfg["target_dataset"]
        self._dataset = DATASET_REGISTRY[self._target_dataset_name]()
        self._dataset.initiate_dataset()

        fd, temp_config_path = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        self._cfg.save(temp_config_path)

        self._artifacts_manager = ArtifactManager(
            algorithm_name=self._algorithm_name,
            dataset=self._dataset,
        )
        try:
            self._parameters = FIFParameters(temp_config_path)
        finally:
            try:
                os.remove(temp_config_path)
            except FileNotFoundError:
                pass

        self._lcg = self._init_graph()
        self._node_indexers = self._init_indexers(
            artifacts_manager=self._artifacts_manager,
            parameters=self._parameters,
        )
        self._edge_indexer = self._init_edge_indexer()
        self._tree_indexer = self._init_tree_indexer()
        self._subimage_indexer = self._init_subimage_indexer()
        
        return



    def _init_graph(self) -> LayeredComponentGraph:
        
        """Load cached graph if present; otherwise build and cache."""

        # Knowledge-graph datasets (DB15K): graph built from the KG, not from documents.
        from src.algorithm.fif.data_structure.kg_graph.fif_loader import is_kg_dataset, load_kg_graph
        if is_kg_dataset(self._dataset):
            return load_kg_graph(self._dataset, self._artifacts_manager.cache_path, log=logger.info)

        graph_path = os.path.join(self._artifacts_manager.cache_path, "graph.pickle")
        if IOUtils.check_file_exists(graph_path):
            logger.info(f"[IndexerServer] Loading graph from {graph_path}")
            try:
                return IOUtils.load_pickle(graph_path)
            except Exception as exc:
                logger.warning(f"[IndexerServer] Failed to load cached graph ({exc}); rebuilding.")

        logger.info("[IndexerServer] Graph not found; building new graph …")
        graph = LayeredComponentGraph(
            dataset=self._dataset,
            artifact_manager=self._artifacts_manager,
        )
        graph.generate_from_files()
        try:
            IOUtils.generate_directory(os.path.dirname(graph_path))
            IOUtils.save_pickle(graph, graph_path)
            logger.info(f"[IndexerServer] Graph saved to {graph_path}")
        except Exception as exc:
            logger.warning(f"[IndexerServer] Failed to save graph cache ({exc})")
            
        return graph




    def _init_indexers(
        self,
        artifacts_manager: ArtifactManager,
        parameters: FIFParameters,
    ) -> List[NodeIndexer]:
        """Load embeddings and build FAISS indices for document, component, and subcomponent levels."""
        level_to_indexer: List[NodeIndexer] = [NodeIndexer(), NodeIndexer(), NodeIndexer()]
        target_emb_savedir = os.path.join(artifacts_manager.embeddings_path, parameters.embedder_model)

        # doc
        doc_pairs = [
            (os.path.join(target_emb_savedir, "document_title" + ".pt"), os.path.join(target_emb_savedir, "document_title" + ".json")),
        ]
        level_to_indexer[LCGLayer.DOC.value].load_embeddings(doc_pairs, show_progress=True)
        level_to_indexer[LCGLayer.DOC.value].create_index(gpu_id=parameters.index_gpu_num)

        # comp
        comp_pairs = [
            (os.path.join(target_emb_savedir, "text" + ".pt"), os.path.join(target_emb_savedir, "text" + ".json")),
            (os.path.join(target_emb_savedir, "table" + ".pt"), os.path.join(target_emb_savedir, "table" + ".json")),
            (os.path.join(target_emb_savedir, "image" + ".pt"), os.path.join(target_emb_savedir, "image" + ".json")),
        ]
        level_to_indexer[LCGLayer.COMP.value].load_embeddings(comp_pairs, show_progress=True)
        level_to_indexer[LCGLayer.COMP.value].create_index(gpu_id=parameters.index_gpu_num)

        # subcomp
        subcomp_pairs = [
            (os.path.join(target_emb_savedir, "sentence" + ".pt"), os.path.join(target_emb_savedir, "sentence" + ".json")),
            (os.path.join(target_emb_savedir, "table_segment" + ".pt"), os.path.join(target_emb_savedir, "table_segment" + ".json")),
            (os.path.join(target_emb_savedir, "subimage" + ".pt"), os.path.join(target_emb_savedir, "subimage" + ".json")),
        ]
        level_to_indexer[LCGLayer.SUBCOMP.value].load_embeddings(subcomp_pairs, show_progress=True)
        level_to_indexer[LCGLayer.SUBCOMP.value].create_index(gpu_id=parameters.index_gpu_num)

        return level_to_indexer



    def _init_subimage_indexer(self) -> Optional[NodeIndexer]:
        """Image-only index over the subimage shard, used when full_search_image_slots > 0."""
        if int(getattr(self._parameters, "full_search_image_slots", 0)) <= 0:
            return None
        emb_dir = os.path.join(self._artifacts_manager.embeddings_path, self._parameters.embedder_model)
        pt, js = os.path.join(emb_dir, "subimage.pt"), os.path.join(emb_dir, "subimage.json")
        if not (os.path.exists(pt) and os.path.exists(js)) or torch.load(pt, map_location="cpu").shape[0] == 0:
            logger.warning("[IndexerServer] full_search_image_slots > 0 but the subimage shard is empty; ignored.")
            return None
        indexer = NodeIndexer()
        indexer.load_embeddings([(pt, js)], show_progress=True)
        indexer.create_index(gpu_id=self._parameters.index_gpu_num)
        return indexer



    def _init_edge_indexer(self) -> EdgeIndexer:
        """Initialize the edge indexer with subcomponent embeddings."""
        edge_indexer = EdgeIndexer()
        edge_indexer.init_whole_embeddings(
            subcomp_indexer = self._node_indexers[LCGLayer.SUBCOMP.value],
            device          = f"cuda:{self._parameters.index_gpu_num}",
        )
        return edge_indexer


    def _init_tree_indexer(self) -> Optional[TreeIndexer]:
        """Initialize TreeIndexer for vector-based neighbor scoring."""
        try:
            tree_indexer = TreeIndexer(graph=self._lcg)
            tree_indexer.init_whole_embeddings(
                doc_indexer=self._node_indexers[LCGLayer.DOC.value],
                comp_indexer=self._node_indexers[LCGLayer.COMP.value],
                subcomp_indexer=self._node_indexers[LCGLayer.SUBCOMP.value],
                device=f"cuda:{self._parameters.index_gpu_num}",
            )
            return tree_indexer
        except Exception as exc:
            logger.error(f"[IndexerServer] TreeIndexer init failed: {exc}")
            return None


    def run(self, workers: int = 1, limit_concurrency: Optional[int] = None) -> None:
        logger.info(
            "Starting indexer server on %s:%s (workers=%s, limit_concurrency=%s)",
            self._host,
            self._port,
            workers,
            limit_concurrency,
        )
        uvicorn.run(
            self._app,
            host=self._host,
            port=self._port,
            workers=workers,
            limit_concurrency=limit_concurrency,
        )


if __name__ == "__main__":
    args = parse_arguments()
    server = IndexerServer(args)
    # Single worker; concurrency serialized via locks to avoid FAISS/tree contention.
    server.run(workers=1, limit_concurrency=None)
