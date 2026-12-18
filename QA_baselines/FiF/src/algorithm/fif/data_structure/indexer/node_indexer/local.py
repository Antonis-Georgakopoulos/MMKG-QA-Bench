# src/basic_class/indexer.py
# Author: Joohyung Yun - DSLab, POSTECH
# A simple wrapper that (1) loads multiple embedding shards,
# (2) builds a FAISS IndexFlatIP, and (3) serves k‑NN queries.

from __future__ import annotations
import os, json
from typing import List, Tuple, Dict, Any

import faiss
import torch
import time
from tqdm import tqdm

from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID


class NodeIndexer:
    """Utility for concatenating embedding shards and running FAISS k‑NN."""

    # ───────────────────────────────
    # Construction & data loading
    # ───────────────────────────────
    def __init__(self):
        
        self._embeddings:   torch.Tensor    | None      = None   # (N, D)
        self._idx2nid:      Dict[str, Type_NID]  | None      = None
        self._nid2idx:      Dict[Type_NID, int]  | None      = None
        self._faiss_index:  faiss.Index     | None      = None
        self._vector_dim:   int             | None      = None
        self._embeddings_device_cache: Dict[str, torch.Tensor] = {}
        
        return 
        

    @staticmethod
    def _load_tensor(pt_path: str) -> torch.Tensor:
        if not os.path.exists(pt_path):
            raise FileNotFoundError(pt_path)
        return torch.load(pt_path, map_location="cpu")

    @staticmethod
    def _load_index(json_path: str) -> dict:
        if not os.path.exists(json_path):
            raise FileNotFoundError(json_path)
        with open(json_path, "r") as f:
            return json.load(f)



    def load_embeddings(
        self,
        file_pairs: List[Tuple[str, str]],
        show_progress: bool = True,
    ) -> None:
        """
        Args
        ----
        file_pairs : list of `(embedding_pt, index_json)` absolute paths.
                     The rows must align within each pair.
        """
        embeddings = []
        idx_maps   = []
        lengths    = []

        iterator = file_pairs
        if show_progress:
            iterator = tqdm(iterator, desc = "Loading shards")

        for emb_path, idx_path in iterator:
            tens = self._load_tensor(emb_path)
            idxs = self._load_index(idx_path)
            embeddings.append(tens)
            idx_maps.append(idxs)
            lengths.append(tens.shape[0])

        # Concatenate shards
        self._embeddings  = torch.cat(embeddings, dim=0)
        self._vector_dim  = self._embeddings.shape[1]
        self._embeddings_device_cache.clear()

        # Merge index maps with running offset
        merged, offset = {}, 0
        for local_map, length in zip(idx_maps, lengths):
            for k, v in local_map.items():
                merged[str(offset + int(k))] = v
            offset += length
        self._idx2nid = merged

        assert len(self._idx2nid) == self._embeddings.shape[0], \
            "Index map size does not equal embedding rows"
            
        # (NEW) Build reverse map
        # Note that each target is likely a list or tuple: [filename, component_id]
        # We'll store it as a tuple for dictionary keys
        self._nid2idx = {}
        for idx_str, target_info in self._idx2nid.items():
            # Make sure we handle if target_info is a list
            if isinstance(target_info, list):
                tkey = tuple(target_info)
            else:
                # If it's some other structure, adapt as needed
                tkey = target_info
            self._nid2idx[tkey] = int(idx_str)
            
        return


    # ───────────────────────────────
    # FAISS index creation
    # ───────────────────────────────
    def create_index(
        self, 
        gpu_id: int = -1
    ) -> None:
        """
        Build an **IndexFlatIP** either on CPU or a single GPU.

        gpu_id = −1 → CPU; otherwise the CUDA device ordinal.
        """
        if self._embeddings is None:
            raise RuntimeError("Call load_embeddings() first.")

        start_time = time.time()

        cpu_index = faiss.IndexFlatIP(self._vector_dim)
        if gpu_id >= 0 and torch.cuda.is_available():
            res           = faiss.StandardGpuResources()
            self._faiss_index = faiss.index_cpu_to_gpu(res, gpu_id, cpu_index)
            backend = f"GPU:{gpu_id}"
        else:
            self._faiss_index = cpu_index
            backend = "CPU"

        # Cast to float32 numpy for FAISS
        # self._faiss_index.add(self._embeddings.numpy().astype("float32"))
        emb_for_faiss = self._embeddings
        if emb_for_faiss.dtype != torch.float32:
            print(f"[Indexer] Casting embeddings from {emb_for_faiss.dtype} → float32 for FAISS")
            emb_for_faiss = emb_for_faiss.to(torch.float32)

        # hand the (N, D) numpy array to faiss
        self._faiss_index.add(emb_for_faiss.cpu().numpy())
        
        end_time = time.time()
        print(f"[Indexer] FAISS index creation took {end_time - start_time:.2f} sec")
        print(f"[Indexer] Built {backend} IndexFlatIP "
              f"({self._embeddings.shape[0]:,} × {self._vector_dim})")
        
        return    



    # ───────────────────────────────
    # k‑NN search
    # ───────────────────────────────
    @torch.no_grad()
    def knn_search(
        self,
        query_vec: torch.Tensor,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Return `[{'nid': [docname, cid], 'score': float}, ...]`
        matching the semantics you requested.
        """
        if self._faiss_index is None:
            raise RuntimeError("Call create_index() first.")

        # q_np = query_vec.detach().cpu().reshape(1, -1).numpy().astype("float32")
        q_np = (query_vec.detach()
                  .cpu()
                  .to(torch.float32)     #  ← cast first
                  .reshape(1, -1)
                  .numpy())

        dists, idxs = self._faiss_index.search(q_np, top_k)

        results = []
        for idx, score in zip(idxs[0], dists[0]):
            nid = self._idx2nid[str(int(idx))]
            results.append({"nid": nid, "score": float(score)})

        return results

    def get_embeddings(self) -> torch.Tensor:
        """Expose the entire embedding matrix (N, D)."""
        return self._embeddings

    def get_embeddings_on_device(self, device: str) -> torch.Tensor:
        """
        Return embeddings on the requested device, caching per device to avoid duplicate copies.
        """
        if self._embeddings is None:
            raise RuntimeError("Call load_embeddings() first.")

        target = device or "cpu"
        if target.startswith("cuda") and not torch.cuda.is_available():
            target = "cpu"

        cache_key = str(target)
        if cache_key in self._embeddings_device_cache:
            return self._embeddings_device_cache[cache_key]

        emb = self._embeddings
        target_device = torch.device(target)
        if emb.device == target_device:
            self._embeddings_device_cache[cache_key] = emb
            return emb

        emb_on_device = emb.to(target_device, non_blocking=True)
        self._embeddings_device_cache[cache_key] = emb_on_device
        return emb_on_device

    def get_vector_idx_for_nid(self, nid: Type_NID) -> int:
        """
        The reverse: given [filename, component_id], get row index.
        """
        
        if isinstance(nid, list):
            nid = tuple(nid)
        if nid not in self._nid2idx:
            raise KeyError(f"Target {nid} not in index.")
        return self._nid2idx[nid]
    
    
    
