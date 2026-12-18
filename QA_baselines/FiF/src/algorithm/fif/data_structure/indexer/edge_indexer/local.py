from __future__ import annotations

import os
import json
import torch



from typing import List, Tuple, Dict, Any


from src.algorithm.fif.data_structure.indexer.node_indexer.local import NodeIndexer
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID



class EdgeIndexer:
    """
    Utility that:
      • Filters out a subset of “low-level embeddings” relevant to a subgraph
      • Performs a big matrix multiplication with sub-query embeddings (on GPU if available)
      • Includes each top-level node's own row (if present) as a “child,”
        so that if no subcomponents exist, the node isn't forced to zero score
      • Moves each node's final (Q,) max-sim vector to CPU for “late interaction”
      • Scores edges or nodes on-demand, reusing that CPU data
    """

    def __init__(self):
        # Entire low-level embeddings, typically on GPU
        self._embeddings_all:           torch.Tensor            = None
        self._target2idx_all:           Dict[Type_NID, int]     = None

        # Subindex data for one query
        self._comp_nid_to_subcomp_nids: Dict[Type_NID, List[Type_NID]] = {}
        self._nid_sub:                  List[Type_NID]          = []
        self._nid_to_row:               Dict[Type_NID, int]     = {}
        self._embeddings_sub:           torch.Tensor            = None   # shape (N_sub, D) on GPU

        # Full subquery scores: (Q, N_sub) on GPU (for debugging/logs)
        self._subquery_scores: torch.Tensor = None

        # Precomputed node-level data on CPU for scoring
        #   _node_subq_scores[node] = a CPU tensor of shape (Q,) storing max-sim per subquery
        #   _node_total_score[node] = float, sum of that (Q,) vector
        self._node_subq_scores:         Dict[Type_NID, torch.Tensor] = {}
        self._node_total_score:         Dict[Type_NID, float]        = {}


    def _get_subcomp_nids_num(self):
        return len(self._nid_sub)



    # ──────────────────────────────────────────────────────────
    # Step 1: Move full low-level embeddings to GPU
    # ──────────────────────────────────────────────────────────
    def init_whole_embeddings(
        self,
        subcomp_indexer: NodeIndexer,
        device: str = "cuda:0"
    ) -> None:
        """
        1) Moves the entire low-level embedding matrix to GPU (if available).
        2) References so we can slice from it later.
        """
        if not torch.cuda.is_available():
            device = "cpu"  # fallback to CPU if no GPU
        self._embeddings_all = subcomp_indexer.get_embeddings_on_device(device)
        self._target2idx_all = subcomp_indexer._nid2idx
        
        return



    # ──────────────────────────────────────────────────────────
    # Step 2: Build subindex for a set of top-level nodes
    # ──────────────────────────────────────────────────────────
    def build_index(
        self,
        comp_nids: List[Type_NID],
        graph: LayeredComponentGraph
    ) -> None:
        """
        Gathers all children for each top-level NID in 'comp_nids'.
        Also includes the top-level node's own row if it exists in the
        low-level index. Then we build a GPU slice of the relevant embeddings.
        """
        # Clear old data
        self._comp_nid_to_subcomp_nids.clear()
        self._nid_sub.clear()
        self._nid_to_row.clear()
        self._embeddings_sub = None
        self._subquery_scores = None

        self._node_subq_scores.clear()
        self._node_total_score.clear()

        if self._embeddings_all is None:
            raise RuntimeError("You must call init_whole_embeddings() first.")

        device = self._embeddings_all.device

        # 1) gather children
        child_nid_set = set()
        for comp_nid in comp_nids:
            docname, comp_cid = comp_nid

            # Get the node and its children using Node methods
            node = graph.get_node_by_nid(docname, comp_cid)
            children_nodes: List[Node] = node.get_children_nodes()
            child_nid_list = []

            # Add each subcomponent
            for child_node in children_nodes:
                child_component = child_node.get_component()
                child_nid = child_component.get_nid()  # e.g. ("file.json", "p_3_s2")
                child_nid_list.append(child_nid)
                child_nid_set.add(child_nid)

            # NEW: Include the top-level node's own embedding if it exists
            # so that if no subcomponents exist, we can still get a non-zero score
            if comp_nid in self._target2idx_all:
                # Only add if not already in the children
                if comp_nid not in child_nid_list:
                    child_nid_list.append(comp_nid)
                child_nid_set.add(comp_nid)

            self._comp_nid_to_subcomp_nids[comp_nid] = child_nid_list

        # 2) slice out relevant rows from GPU
        sorted_children = sorted(child_nid_set, key = lambda x: (x[0], x[1]))
        local_rows = []
        for nid in sorted_children:
            idx_in_master = self._target2idx_all.get(nid, None)
            if idx_in_master is not None:
                local_rows.append(idx_in_master)
                self._nid_sub.append(nid)

        if local_rows:
            rows_t = torch.tensor(local_rows, device=device, dtype=torch.long)
            self._embeddings_sub = self._embeddings_all.index_select(0, rows_t)  # shape: (N_sub, D)
        else:
            # No rows found => empty subindex
            self._embeddings_sub = torch.empty(0, device = device)
    
        return



    # ──────────────────────────────────────────────────────────
    # Step 3: Compute subquery scores (Q, N_sub) on GPU,
    #         then produce each node's “max across children” vector
    #         and move it to CPU for cheaper repeated usage
    # ──────────────────────────────────────────────────────────
    def compute_subquery_scores(
        self, 
        subquery_vectors: List[torch.Tensor]
    ) -> None:
        """
        1) Stack subqueries => shape (Q, D)
        2) GPU matmul => shape (Q, N_sub)
        3) For each top-level node, gather the relevant columns, do max over children => shape (Q,)
           Move that per-node vector to CPU and store sum in _node_total_score[node].
        """
        if not subquery_vectors:
            return

        device = self._embeddings_sub.device
        E = self._embeddings_sub
        if E.size(0) == 0:
            # subindex is empty
            return

        # (Q, D)
        Qmat = torch.stack(subquery_vectors, dim=0).to(device, dtype=E.dtype)

        # (Q, N_sub)
        self._subquery_scores = torch.matmul(Qmat, E.T)

        # Build a local map from GCID->row for the subindex
        self._nid_to_row = {}
        for i, gcid in enumerate(self._nid_sub):
            self._nid_to_row[gcid] = i

        # For each top-level node => gather child rows => do max => store on CPU
        for node, child_gcids in self._comp_nid_to_subcomp_nids.items():
            valid_rows = [self._nid_to_row[c] for c in child_gcids if c in self._nid_to_row]
            if not valid_rows:
                # No rows => (Q,) = 0
                node_vec_cpu = torch.zeros(Qmat.size(0))
                self._node_subq_scores[node] = node_vec_cpu
                self._node_total_score[node] = 0.0
                continue

            rows_t = torch.tensor(valid_rows, device=device, dtype=torch.long)
            sub_mat = self._subquery_scores.index_select(1, rows_t)  # shape: (Q, R)
            node_vec_gpu = torch.max(sub_mat, dim=1).values          # shape: (Q,)

            node_vec_cpu = node_vec_gpu.cpu()  # move to CPU
            self._node_subq_scores[node] = node_vec_cpu
            self._node_total_score[node] = float(node_vec_cpu.sum().item())
            
        return



    # ──────────────────────────────────────────────────────────
    # Late Interaction: Node & Edge scoring (CPU only)
    # ──────────────────────────────────────────────────────────
    def score_node(
        self, 
        node_tuple: Tuple[Type_NID]
    ) -> Tuple[
        List[Type_NID], 
        float
    ]:
        """
        Returns ([node], node_score) using the CPU data stored in _node_total_score.
        """
        if len(node_tuple) != 1:
            raise ValueError(f"Expected exactly one node in node_tuple, got {node_tuple}")
        node = node_tuple[0]
        score_val = self._node_total_score.get(node, 0.0)
        return [node], score_val



    def score_edge(
        self, 
        edge_nodes: List[Type_NID]
    ) -> Tuple[
        List[Type_NID], 
        float
    ]:
        """
        Summation of per-subquery max-sim across children from node A & B,
        implemented as elementwise max of the two (Q,) CPU vectors, then compare
        with single-node best. Return whichever is higher.
        """
        if len(edge_nodes) != 2:
            raise ValueError("score_edge() requires exactly two nodes")

        nodeA, nodeB = edge_nodes
        nodeA_vec = self._node_subq_scores.get(nodeA, None)
        nodeB_vec = self._node_subq_scores.get(nodeB, None)

        if nodeA_vec is None:
            nodeA_vec = torch.zeros(0)
        if nodeB_vec is None:
            nodeB_vec = torch.zeros(0)

        # If both vectors are length = 0 => total = 0
        if nodeA_vec.numel() == 0 and nodeB_vec.numel() == 0:
            return edge_nodes, 0.0

        if nodeA_vec.numel() == 0:
            edge_score = self._node_total_score.get(nodeB, 0.0)
        elif nodeB_vec.numel() == 0:
            edge_score = self._node_total_score.get(nodeA, 0.0)
        else:
            merged_vec = torch.max(nodeA_vec, nodeB_vec)
            edge_score = float(merged_vec.sum().item())

        # Compare with single-node best
        scoreA = self._node_total_score.get(nodeA, 0.0)
        scoreB = self._node_total_score.get(nodeB, 0.0)
        best_single = max(scoreA, scoreB)

        if best_single >= edge_score:
            # Return whichever node had the best_single
            if scoreA >= scoreB:
                return [nodeA], scoreA
            else:
                return [nodeB], scoreB
        else:
            return edge_nodes, edge_score
