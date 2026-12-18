# src/algorithm/fif/data_structure/indexer/tree_indexer.py
from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import torch

from src.algorithm.fif.data_structure.indexer.node_indexer.local import NodeIndexer
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Node, Type_NID




class TreeIndexer:
    
    """
    TreeIndexer:
      - Holds embeddings for 3 levels: document / component / subcomponent
      - Given candidate nodes (comp_nids) and a depth:
          * collects descendants at EXACT depth
          * slices the corresponding embedding rows into _embeddings_sub
      - Given a set of subquery vectors:
          * computes (Q, N_sub) similarity matrix (cartesian product)
          * for each candidate nid, late-interacts by:
                max over its descendant columns per subquery  -> (Q,)
                sum over Q -> scalar score
      - Can score single node and rank top-k candidates.

    Notes:
      - This uses ONLY tree children (Node.get_children_nodes), not neighbor edges.
      - This expects you pass a LayeredComponentGraph to __init__.
    """

    ROOT_CID = "root"

    # ---------------------------
    # Construction
    # ---------------------------
    def __init__(
        self, 
        graph: LayeredComponentGraph = None
    ) -> None:
        
        self._graph: LayeredComponentGraph = graph

        # Whole embeddings (moved to device in init_whole_embeddings)
        self._emb_doc_all: torch.Tensor         = None
        self._nid2idx_doc: Dict[Type_NID, int]  = None

        self._emb_comp_all: torch.Tensor        = None
        self._nid2idx_comp: Dict[Type_NID, int] = None

        self._emb_subcomp_all: torch.Tensor         = None
        self._nid2idx_subcomp: Dict[Type_NID, int]  = None

        # Cached device
        self._device: torch.device                  = None

        # Per-query subindex state
        self._candidate_nids: List[Type_NID]        = []
        self._depth: int                            = 0

        # candidate -> descendant nids (exact depth)
        self._cand2desc: Dict[Type_NID, List[Type_NID]] = {}

        # Subindex rows
        self._nid_sub: List[Type_NID]               = []
        self._nid_to_row: Dict[Type_NID, int]       = {}
        self._embeddings_sub: torch.Tensor          = None  # (N_sub, D) on device

        # (Q, N_sub) scores on device
        self._subquery_scores: torch.Tensor         = None

        # Precomputed node-level data on CPU
        self._node_subq_scores: Dict[Type_NID, torch.Tensor] = {}  # nid -> (Q,) on CPU
        self._node_total_score: Dict[Type_NID, float] = {}         # nid -> float

    

    # ---------------------------
    # Step 1: Move full embeddings to device
    # ---------------------------
    def init_whole_embeddings(
        self,
        doc_indexer:        NodeIndexer,
        comp_indexer:       NodeIndexer,
        subcomp_indexer:    NodeIndexer,
        device:             str = "cuda:0",
    ) -> None:
        
        """
        Same spirit as EdgeIndexer.init_whole_embeddings(), but for 3 embedding stores.

        Inputs:
          - 3 NodeIndexers (document/component/subcomponent)
          - device string

        Output:
          - None
        """
        if not torch.cuda.is_available():
            device = "cpu"
        target_device = device
        self._device = torch.device(target_device)

        # Move embedding matrices
        emb_doc     = doc_indexer.get_embeddings_on_device(target_device)
        emb_comp    = comp_indexer.get_embeddings_on_device(target_device)
        emb_sub     = subcomp_indexer.get_embeddings_on_device(target_device)

        if emb_doc is None or emb_comp is None or emb_sub is None:
            raise RuntimeError("One of the indexers has no embeddings loaded (call load_embeddings() first).")

        # Basic dim consistency check (optional but strongly recommended)
        d_doc   = emb_doc.shape[1]
        d_comp  = emb_comp.shape[1]
        d_sub   = emb_sub.shape[1]
        if not (d_doc == d_comp == d_sub):
            raise ValueError(
                f"Embedding dims differ: doc={d_doc}, comp={d_comp}, subcomp={d_sub}. "
                f"TreeIndexer assumes the same D for dot-product scoring."
            )

        self._emb_doc_all       = emb_doc.to( self._device, non_blocking=True)
        self._emb_comp_all      = emb_comp.to(self._device, non_blocking=True)
        self._emb_subcomp_all   = emb_sub.to( self._device, non_blocking=True)

        # Save reverse maps
        self._nid2idx_doc       = doc_indexer._nid2idx
        self._nid2idx_comp      = comp_indexer._nid2idx
        self._nid2idx_subcomp   = subcomp_indexer._nid2idx

        if self._nid2idx_doc is None or self._nid2idx_comp is None or self._nid2idx_subcomp is None:
            raise RuntimeError("One of the indexers has no nid->idx map (did load_embeddings() run?).")



    # ---------------------------
    # Step 2: Build a subindex for descendants at depth
    # ---------------------------
    def build_index(
        self, 
        comp_nids:  List[Type_NID], 
        depth:      int
    ) -> None:
        
        """
        Inputs:
          - comp_nids: candidate nodes at a single level (document/component/subcomponent)
          - depth: exact tree depth of descendants to keep (0=self, 1=children, 2=grandchildren, ...)

        Output:
          - None

        Behavior:
          - Collects descendants at EXACT depth for each candidate
          - Unions them, slices the relevant embedding rows into _embeddings_sub
        """
        if self._device is None:
            raise RuntimeError("Call init_whole_embeddings() first.")
        if self._graph is None:
            raise RuntimeError("TreeIndexer needs a LayeredComponentGraph (pass it into __init__).")
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}")

        # Clear old state
        self._candidate_nids = list(comp_nids)
        self._depth = depth
        self._cand2desc.clear()

        self._nid_sub.clear()
        self._nid_to_row.clear()
        self._embeddings_sub = None
        self._subquery_scores = None

        self._node_subq_scores.clear()
        self._node_total_score.clear()

        if not self._candidate_nids:
            # No candidates => empty subindex
            # Pick a reasonable empty tensor shape
            # (we can infer D from doc embeddings)
            D = int(self._emb_doc_all.shape[1])  # type: ignore[union-attr]
            self._embeddings_sub = torch.empty((0, D), device=self._device)
            return

        # Infer anchor level from first candidate, and enforce homogeneity
        anchor_level = self._infer_level_from_cid(self._candidate_nids[0][1])
        for nid in self._candidate_nids[1:]:
            lvl = self._infer_level_from_cid(nid[1])
            if lvl != anchor_level:
                raise ValueError(
                    "comp_nids must be all from the same level for a single build_index() call. "
                    f"Got mixed levels: first={self._candidate_nids[0]}(lvl={anchor_level}), "
                    f"found={nid}(lvl={lvl})."
                )

        target_level = anchor_level + depth
        # If target_level beyond our 3-level embedding stores => empty
        if target_level > 2:
            # Still compute cand2desc (it will likely be empty too), but embeddings_sub becomes empty
            desc_union: set[Type_NID] = set()
            for cand in self._candidate_nids:
                root = self._get_node_obj(cand)
                desc_nodes = self._descendants_at_exact_depth(root, depth)
                desc_nids = [n.get_nid() for n in desc_nodes]
                # unique while preserving order
                desc_nids = list(dict.fromkeys(desc_nids))
                self._cand2desc[cand] = desc_nids
                desc_union.update(desc_nids)

            # No embeddings available for target level
            D = int(self._emb_doc_all.shape[1])  # type: ignore[union-attr]
            self._embeddings_sub = torch.empty((0, D), device=self._device)
            return

        # Gather descendants for each candidate
        desc_union: set[Type_NID] = set()
        for cand in self._candidate_nids:
            root = self._get_node_obj(cand)
            desc_nodes = self._descendants_at_exact_depth(root, depth)
            desc_nids = [n.get_nid() for n in desc_nodes]
            # unique per candidate while preserving order
            desc_nids = list(dict.fromkeys(desc_nids))
            self._cand2desc[cand] = desc_nids
            desc_union.update(desc_nids)

        # Slice embeddings from the *target* level store
        E_all, nid2idx = self._select_level_store(target_level)
        device = E_all.device
        D = int(E_all.shape[1])

        # deterministic ordering
        sorted_desc = sorted(desc_union, key=lambda x: (x[0], x[1]))

        local_rows: List[int] = []
        for nid in sorted_desc:
            idx = nid2idx.get(nid, None)
            if idx is None:
                continue
            local_rows.append(idx)
            self._nid_sub.append(nid)

        if local_rows:
            rows_t = torch.tensor(local_rows, device=device, dtype=torch.long)
            self._embeddings_sub = E_all.index_select(0, rows_t)  # (N_sub, D)
        else:
            self._embeddings_sub = torch.empty((0, D), device=device, dtype=E_all.dtype)

        # Build nid -> row in subindex
        self._nid_to_row = {nid: i for i, nid in enumerate(self._nid_sub)}

    # ---------------------------
    # Step 3: Compute subquery scores and cache node scores on CPU
    # ---------------------------
    def compute_subquery_scores(
        self, 
        subquery_vectors: List[torch.Tensor]
    ) -> None:
        """
        Inputs:
          - subquery_vectors: list of (D,) tensors

        Output:
          - None

        Behavior:
          - Computes (Q, N_sub) dot-products on device
          - For each candidate nid:
              late interaction = max over its descendant columns per subquery (Q,)
              node score = sum over Q
          - Stores node vectors on CPU for cheap reuse.
        """
        if self._embeddings_sub is None:
            raise RuntimeError("Call build_index() first.")
        if not subquery_vectors:
            return

        E = self._embeddings_sub
        if E.size(0) == 0:
            # empty subindex => all zeros
            Q = len(subquery_vectors)
            for cand in self._candidate_nids:
                vec_cpu = torch.zeros(Q, dtype=torch.float32)
                self._node_subq_scores[cand] = vec_cpu
                self._node_total_score[cand] = 0.0
            return

        device = E.device

        # (Q, D)
        Qmat = torch.stack(subquery_vectors, dim = 0).to(device = device, dtype = E.dtype)

        # (Q, N_sub)
        self._subquery_scores = torch.matmul(Qmat, E.T)

        Q = int(Qmat.size(0))

        # For each candidate: gather descendant columns and max
        for cand, desc_nids in self._cand2desc.items():
            valid_cols = [self._nid_to_row[n] for n in desc_nids if n in self._nid_to_row]
            if not valid_cols:
                vec_cpu = torch.zeros(Q, dtype=torch.float32)
                self._node_subq_scores[cand] = vec_cpu
                self._node_total_score[cand] = 0.0
                continue

            cols_t = torch.tensor(valid_cols, device=device, dtype=torch.long)
            sub_mat = self._subquery_scores.index_select(1, cols_t)  # (Q, R)
            node_vec_gpu = torch.max(sub_mat, dim=1).values          # (Q,)
            node_vec_cpu = node_vec_gpu.detach().cpu()

            self._node_subq_scores[cand] = node_vec_cpu
            self._node_total_score[cand] = float(node_vec_cpu.sum().item())
            
        return



    # ---------------------------
    # Scoring and ranking
    # ---------------------------
    def score_node(self, nid: Type_NID) -> float:
        """
        Input:
          - nid: a candidate nid (one of the comp_nids used in build_index)

        Output:
          - float score (late interaction)
        """
        return float(self._node_total_score.get(nid, 0.0))

    def rank_nodes(self, k: int) -> List[Type_NID]:
        """
        Input:
          - k: top-k

        Output:
          - list of candidate nids sorted by descending score
        """
        if k <= 0:
            return []

        # Only rank the last build_index() candidates
        items = [(nid, float(self._node_total_score.get(nid, 0.0))) for nid in self._candidate_nids]

        # Sort by score desc, then nid asc for determinism
        items.sort(key=lambda x: (-x[1], x[0][0], x[0][1]))
        return [nid for nid, _ in items[:k]]



    # ---------------------------
    # Helpers
    # ---------------------------
    @staticmethod
    def _infer_level_from_cid(cid: str) -> int:
        """
        0 = document, 1 = component, 2 = subcomponent
        """
        if cid == TreeIndexer.ROOT_CID:
            return 0
        n_underscores = cid.count("_")
        if n_underscores == 1:
            return 1
        if n_underscores >= 2:
            return 2
        raise ValueError(
            f"Cannot infer node level from cid='{cid}'. "
            f"Expected 'root' or ids containing '_' (e.g., p_0, p_0_s0)."
        )

    def _get_node_obj(self, nid: Type_NID) -> Node:
        if self._graph is None:
            raise RuntimeError("TreeIndexer needs a LayeredComponentGraph (pass it into __init__).")

        docname, cid = nid
        if cid == self.ROOT_CID:
            return self._graph.get_rootnode_by_filename(docname)
        return self._graph.get_node_by_nid(docname, cid)

    @staticmethod
    def _descendants_at_exact_depth(root: Node, depth: int) -> List[Node]:
        """
        Returns nodes at EXACT depth from `root` via children pointers.
        depth=0 -> [root]
        depth=1 -> children
        depth=2 -> grandchildren
        ...
        """
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}")

        current = [root]
        if depth == 0:
            return current

        for _ in range(depth):
            nxt: List[Node] = []
            for n in current:
                nxt.extend(n.get_children_nodes())
            current = nxt
            if not current:
                break
        return current

    def _select_level_store(
        self, target_level: int
    ) -> Tuple[torch.Tensor, Dict[Type_NID, int]]:
        """
        Returns (E_all, nid2idx) for the embedding level.
        """
        if target_level == 0:
            if self._emb_doc_all is None or self._nid2idx_doc is None:
                raise RuntimeError("Document embeddings are not initialized.")
            return self._emb_doc_all, self._nid2idx_doc
        if target_level == 1:
            if self._emb_comp_all is None or self._nid2idx_comp is None:
                raise RuntimeError("Component embeddings are not initialized.")
            return self._emb_comp_all, self._nid2idx_comp
        if target_level == 2:
            if self._emb_subcomp_all is None or self._nid2idx_subcomp is None:
                raise RuntimeError("Subcomponent embeddings are not initialized.")
            return self._emb_subcomp_all, self._nid2idx_subcomp

        raise ValueError(f"target_level must be in {{0,1,2}}, got {target_level}")
    
    
    
    
    
    
    
    
    
    
    



# tests/test_tree_indexer_smoke.py


import random
from typing import List, Tuple, Optional

import torch

from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID
from src.algorithm.fif.data_structure.indexer.node_indexer.local import NodeIndexer
from src.algorithm.fif.data_structure.indexer.tree_indexer.local import TreeIndexer


def _is_doc_nid(nid: Type_NID) -> bool:
    return nid[1] == "root"


def _is_comp_nid(nid: Type_NID) -> bool:
    cid = nid[1]
    return cid != "root" and cid.count("_") == 1


def _is_subcomp_nid(nid: Type_NID) -> bool:
    cid = nid[1]
    return cid != "root" and cid.count("_") >= 2


def _assert_nonincreasing(xs: List[float], eps: float = 1e-6) -> None:
    for i in range(len(xs) - 1):
        assert xs[i] + eps >= xs[i + 1], f"Not sorted: xs[{i}]={xs[i]} < xs[{i+1}]={xs[i+1]}"


def _make_random_subqueries(D: int, Q: int = 4, seed: int = 0) -> List[torch.Tensor]:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return [torch.randn(D, generator=g) for _ in range(Q)]


def run_tree_indexer_smoke_test(
    graph: LayeredComponentGraph,
    doc_indexer: NodeIndexer,
    comp_indexer: NodeIndexer,
    subcomp_indexer: NodeIndexer,
    device: str = "cuda:0",
    seed: int = 7,
) -> None:
    """
    Minimal-but-meaningful smoke test for TreeIndexer.

    Assumptions:
      - graph already built and contains documents + tree edges
      - all three indexers already loaded (load_embeddings called)
      - embedding dim D is identical across three indexers
    """
    random.seed(seed)

    # --------------------------
    # 0) Build TreeIndexer
    # --------------------------
    tree = TreeIndexer(graph=graph)
    tree.init_whole_embeddings(
        doc_indexer=doc_indexer,
        comp_indexer=comp_indexer,
        subcomp_indexer=subcomp_indexer,
        device=device,
    )

    D = int(doc_indexer.get_embeddings().shape[1])
    subqueries = _make_random_subqueries(D=D, Q=4, seed=seed)

    # Grab some docnames from the graph
    docnames = list(graph._docname_to_rootnode.keys())
    assert len(docnames) > 0, "Graph has no documents loaded."

    # --------------------------
    # 1) Document-level candidates: depth=1 -> components
    # --------------------------
    sample_docnames = docnames[: min(3, len(docnames))]
    doc_nids: List[Type_NID] = [(dn, "root") for dn in sample_docnames]
    assert all(_is_doc_nid(n) for n in doc_nids)

    tree.build_index(doc_nids, depth=1)
    assert tree._embeddings_sub is not None
    assert tree._embeddings_sub.shape[1] == D

    # Expect subindex NIDs to be component-level (cid has exactly 1 underscore), if any
    if len(tree._nid_sub) > 0:
        assert all(_is_comp_nid(n) for n in tree._nid_sub), \
            f"Expected component nids at doc depth=1, got examples: {tree._nid_sub[:5]}"

    tree.compute_subquery_scores(subqueries)
    ranked_docs = tree.rank_nodes(k=2)
    assert len(ranked_docs) <= 2
    scores_docs = [tree.score_node(n) for n in ranked_docs]
    _assert_nonincreasing(scores_docs)

    # --------------------------
    # 2) Document-level candidates: depth=2 -> subcomponents
    # --------------------------
    tree.build_index(doc_nids, depth=2)
    assert tree._embeddings_sub is not None
    assert tree._embeddings_sub.shape[1] == D

    if len(tree._nid_sub) > 0:
        assert all(_is_subcomp_nid(n) for n in tree._nid_sub), \
            f"Expected subcomponent nids at doc depth=2, got examples: {tree._nid_sub[:5]}"

    tree.compute_subquery_scores(subqueries)
    ranked_docs2 = tree.rank_nodes(k=3)
    assert len(ranked_docs2) <= 3
    scores_docs2 = [tree.score_node(n) for n in ranked_docs2]
    _assert_nonincreasing(scores_docs2)

    # --------------------------
    # 3) Component-level candidates: depth=1 -> subcomponents
    # --------------------------
    # Pick component nids from one document root's children
    one_doc = sample_docnames[0]
    root_node = graph.get_rootnode_by_filename(one_doc)
    comp_nodes = root_node.get_children_nodes()
    comp_nids = [n.get_nid() for n in comp_nodes if _is_comp_nid(n.get_nid())]
    assert len(comp_nids) > 0, f"No component-level children under doc {one_doc}?"

    comp_nids = comp_nids[: min(5, len(comp_nids))]
    tree.build_index(comp_nids, depth=1)

    if len(tree._nid_sub) > 0:
        assert all(_is_subcomp_nid(n) for n in tree._nid_sub), \
            f"Expected subcomponent nids at comp depth=1, got examples: {tree._nid_sub[:5]}"

    tree.compute_subquery_scores(subqueries)
    ranked_comps = tree.rank_nodes(k=3)
    assert len(ranked_comps) <= 3
    scores_comps = [tree.score_node(n) for n in ranked_comps]
    _assert_nonincreasing(scores_comps)

    # --------------------------
    # 4) Leaf-component behavior: if comp has no children, score should become 0 at depth=1
    # --------------------------
    leaf_comp: Optional[Type_NID] = None
    for cn in comp_nodes:
        if len(cn.get_children_nodes()) == 0 and _is_comp_nid(cn.get_nid()):
            leaf_comp = cn.get_nid()
            break

    if leaf_comp is not None:
        tree.build_index([leaf_comp], depth=1)
        tree.compute_subquery_scores(subqueries)
        sc = tree.score_node(leaf_comp)
        assert abs(sc - 0.0) < 1e-6, f"Expected 0 score for leaf comp at depth=1, got {sc}"

    # --------------------------
    # 5) Too-deep depth should produce empty subindex (target_level > 2)
    # --------------------------
    tree.build_index(doc_nids, depth=5)
    assert tree._embeddings_sub is not None
    assert tree._embeddings_sub.size(0) == 0, "Expected empty subindex for depth beyond 2 levels."

    # --------------------------
    # 6) Mixed-level comp_nids should raise ValueError
    # --------------------------
    mixed = [doc_nids[0], comp_nids[0]]
    got_err = False
    try:
        tree.build_index(mixed, depth=1)
    except ValueError:
        got_err = True
    assert got_err, "Expected ValueError when build_index() receives mixed-level candidate nids."

    print("[TreeIndexerTest] ✅ All smoke tests passed.")


# --------------------------------------------------------------------
# Example usage (you said indexers are already given):
#
# from somewhere import graph, doc_indexer, comp_indexer, subcomp_indexer
# run_tree_indexer_smoke_test(graph, doc_indexer, comp_indexer, subcomp_indexer)
# --------------------------------------------------------------------

if __name__ == "__main__":
    raise RuntimeError(
        "This file is meant to be imported and run with already-constructed "
        "`graph`, `doc_indexer`, `comp_indexer`, `subcomp_indexer` objects.\n"
        "Example:\n"
        "  from tests.test_tree_indexer_smoke import run_tree_indexer_smoke_test\n"
        "  run_tree_indexer_smoke_test(graph, doc_indexer, comp_indexer, subcomp_indexer)\n"
    )
