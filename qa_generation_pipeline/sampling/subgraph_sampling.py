"""Mode-specific multimodal subgraph sampling on DB15K.

Implementation of Algorithm 1 ("Mode-specific multimodal subgraph sampling") from
CrossModalQA (Cai et al., 2026, Appendix A.3), adapted to the DB15K multimodal KG.

Graph construction for DB15K (paper notation: G = (V, E_f ∪ E_i)):
  - Factual edges E_f come from DB15K_EntityTriples.txt (entity -> relation -> entity).
    Exact duplicate triples and self-loops are dropped. DB15K_NumericalTriples.txt holds
    literal values (not entity nodes), so it is not part of the traversable graph.
  - Image table M is the set of image files that actually exist under source_knowledge_graphs/DB15K/images/.
  - Image edges E_i are (entity, has_image, image) for every image file in the entity's
    DBIMG folder(s), as listed in DB15K_ImageIndex.txt.
  - Relations in EXCLUDED_RELATIONS (rdf:type, rdfs:seeAlso) stay in E_f but are left out of
    the factual adjacency, so they are never traversed or sampled.

Each saved fact edge carries its relation degrees in the full graph: out_degree is the number
of triples with the same subject and relation, in_degree the number with the same object and
relation. Image edges carry no degrees.

The sampling loop follows Algorithm 1 step by step. The paper does not specify the internals
of RandomBFSFacts; our choices are documented in `random_bfs_facts`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "source_knowledge_graphs" / "DB15K"

HAS_IMAGE_RELATION = "has_image"
EXCLUDED_RELATIONS = frozenset({
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",  # rdf:type
    "http://www.w3.org/2000/01/rdf-schema#seeAlso",  # rdfs:seeAlso
})


# ---------------------------------------------------------------------------
# Graph data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactualEdge:
    edge_id: str
    subject: str  # entity URI
    relation: str  # relation URI
    object: str  # entity URI


@dataclass(frozen=True)
class ImageEdge:
    edge_id: str
    subject: str  # entity URI
    image_id: str  # "image:<DBIMG id>/<file name>", key into the image table
    relation: str = HAS_IMAGE_RELATION


@dataclass
class MultimodalGraph:
    factual_edges: Dict[str, FactualEdge]  # E_f, keyed by edge id
    image_edges: Dict[str, ImageEdge]  # E_i, keyed by edge id
    image_table: Dict[str, Path]  # M, image id -> file path on disk


@dataclass(frozen=True)
class ModeConfig:
    """Sampling configuration θ_m for one question mode m."""

    min_total_edges: int  # L_m, lower end of the total edge budget range
    max_total_edges: int  # U_m, upper end of the total edge budget range
    min_factual_edges: int  # F_m^min
    min_image_entities: int  # I_m^min
    max_image_entities: int  # I_m^max
    max_fact_depth: int  # H_m, max BFS depth (in hops from the seed) of factual expansion
    min_diameter: Optional[int]  # Q_m, lower bound on subgraph hop count; None disables the check


# Configuration of this file's modes; point_questions is sampled (and configured) in
# db15k_point_subgraph_sampling.py.
# These modes come from the paper and are not used in this benchmark. The paper does not report
# their parameter values, so the values below are illustrative.
MODE_CONFIGS: Dict[str, ModeConfig] = {
    "text_to_vision": ModeConfig(
        min_total_edges=3, max_total_edges=6, min_factual_edges=2,
        min_image_entities=1, max_image_entities=2, max_fact_depth=2, min_diameter=3,
    ),
    "vision_to_text_to_vision": ModeConfig(
        min_total_edges=4, max_total_edges=8, min_factual_edges=2,
        min_image_entities=2, max_image_entities=3, max_fact_depth=3, min_diameter=4,
    ),
    "multi_image_intersection": ModeConfig(
        min_total_edges=4, max_total_edges=8, min_factual_edges=2,
        min_image_entities=2, max_image_entities=4, max_fact_depth=2, min_diameter=3,
    ),
    "image_set": ModeConfig(
        min_total_edges=6, max_total_edges=10, min_factual_edges=3,
        min_image_entities=3, max_image_entities=6, max_fact_depth=1, min_diameter=None,
    ),
}


# ---------------------------------------------------------------------------
# Loading DB15K
# ---------------------------------------------------------------------------


def _parse_uri(token: str) -> str:
    if not (token.startswith("<") and token.endswith(">")):
        raise ValueError(f"Expected a <URI> token, got {token!r}")
    return token[1:-1]


def load_db15k(data_dir: Path = DEFAULT_DATA_DIR) -> MultimodalGraph:
    # E_f: factual triples, deduplicated, self-loops removed
    factual_edges: Dict[str, FactualEdge] = {}
    seen_triples: Set[Tuple[str, str, str]] = set()
    with open(data_dir / "DB15K_EntityTriples.txt", encoding="utf-8") as triples_file:
        for line_number, line in enumerate(triples_file, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) != 4 or tokens[3] != ".":
                raise ValueError(f"Malformed triple on line {line_number}: {line!r}")
            triple = (_parse_uri(tokens[0]), _parse_uri(tokens[1]), _parse_uri(tokens[2]))
            subject, relation, obj = triple
            if subject == obj or triple in seen_triples:
                continue
            seen_triples.add(triple)
            edge_id = f"f{len(factual_edges)}"
            factual_edges[edge_id] = FactualEdge(edge_id, subject, relation, obj)

    # entity -> DBIMG folder ids (a few entities have more than one folder)
    image_folders_by_entity: Dict[str, List[str]] = {}
    with open(data_dir / "DB15K_ImageIndex.txt", encoding="utf-8") as index_file:
        for line in index_file:
            if not line.strip():
                continue
            entity_token, folder_id = line.rstrip("\n").split("\t")
            image_folders_by_entity.setdefault(_parse_uri(entity_token), []).append(folder_id)

    # M: only images present on disk; E_i: one has_image edge per (entity, image file)
    image_table: Dict[str, Path] = {}
    image_edges: Dict[str, ImageEdge] = {}
    images_dir = data_dir / "images"
    for entity in sorted(image_folders_by_entity):
        for folder_id in image_folders_by_entity[entity]:
            folder = images_dir / folder_id
            if not folder.is_dir():
                continue
            for image_path in sorted(folder.iterdir()):
                if not image_path.is_file() or image_path.name.startswith("."):
                    continue
                image_id = f"image:{folder_id}/{image_path.name}"
                image_table[image_id] = image_path
                edge_id = f"i{len(image_edges)}"
                image_edges[edge_id] = ImageEdge(edge_id, entity, image_id)

    return MultimodalGraph(factual_edges, image_edges, image_table)


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------


def build_factual_adjacency(
    factual_edges: Dict[str, FactualEdge],
) -> Dict[str, List[Tuple[str, str]]]:
    """A_f: entity -> [(neighbor entity, factual edge id)], traversable in both directions.

    The stored triple keeps its original direction; only traversal is undirected.
    Edges whose relation is in EXCLUDED_RELATIONS are left out.
    """
    factual_adjacency: Dict[str, List[Tuple[str, str]]] = {}
    for edge in factual_edges.values():
        if edge.relation in EXCLUDED_RELATIONS:
            continue
        factual_adjacency.setdefault(edge.subject, []).append((edge.object, edge.edge_id))
        factual_adjacency.setdefault(edge.object, []).append((edge.subject, edge.edge_id))
    return factual_adjacency


def build_image_edges_by_entity(
    image_edges: Dict[str, ImageEdge], image_table: Dict[str, Path]
) -> Dict[str, List[str]]:
    """B(v) = {e ∈ E_i | e.subject = v ∧ e.image_id ∈ M}, as entity -> [image edge id]."""
    image_edges_by_entity: Dict[str, List[str]] = {}
    for edge in image_edges.values():
        if edge.image_id in image_table:
            image_edges_by_entity.setdefault(edge.subject, []).append(edge.edge_id)
    return image_edges_by_entity


RelationDegrees = Counter  # (entity, relation) -> number of triples


def count_relation_degrees(
    factual_edges: Dict[str, FactualEdge],
) -> Tuple[RelationDegrees, RelationDegrees]:
    """Counted once over the full graph: out_degree[(head, relation)], in_degree[(tail, relation)]."""
    out_degree: RelationDegrees = Counter()
    in_degree: RelationDegrees = Counter()
    for edge in factual_edges.values():
        out_degree[(edge.subject, edge.relation)] += 1
        in_degree[(edge.object, edge.relation)] += 1
    return out_degree, in_degree


# ---------------------------------------------------------------------------
# Algorithm helpers
# ---------------------------------------------------------------------------


def random_bfs_facts(
    seed_entity: str,  # s
    factual_adjacency: Dict[str, List[Tuple[str, str]]],  # A_f
    factual_budget: int,  # B − K
    max_fact_depth: int,  # H_m
    rng: random.Random,
) -> List[str]:
    """RandomBFSFacts: randomized breadth-first collection of factual edge ids.

    Implementation choices (unspecified in the paper):
      - neighbors of each dequeued node are visited in a random order;
      - nodes at depth == max_fact_depth are not expanded, so every selected edge
        lies within max_fact_depth hops of the seed;
      - edges to already-discovered nodes are allowed (cycles, parallel relations),
        but each edge id is selected at most once;
      - stops as soon as the budget is filled, or returns fewer edges if the queue empties.
    """
    selected_fact_ids: List[str] = []
    selected_fact_id_set: Set[str] = set()
    discovered_entities = {seed_entity}
    queue = deque([(seed_entity, 0)])

    while queue:
        entity, depth = queue.popleft()
        if depth >= max_fact_depth:
            continue
        neighbors = list(factual_adjacency.get(entity, []))
        rng.shuffle(neighbors)
        for neighbor, edge_id in neighbors:
            if edge_id in selected_fact_id_set:
                continue
            selected_fact_ids.append(edge_id)
            selected_fact_id_set.add(edge_id)
            if len(selected_fact_ids) >= factual_budget:
                return selected_fact_ids
            if neighbor not in discovered_entities:
                discovered_entities.add(neighbor)
                queue.append((neighbor, depth + 1))

    return selected_fact_ids


def build_subgraph_adjacency(
    fact_ids: List[str], image_ids: List[str], graph: MultimodalGraph
) -> Dict[str, Set[str]]:
    """Undirected node adjacency of a candidate subgraph S, image nodes included."""
    adjacency: Dict[str, Set[str]] = {}

    def link(node_a: str, node_b: str) -> None:
        adjacency.setdefault(node_a, set()).add(node_b)
        adjacency.setdefault(node_b, set()).add(node_a)

    for edge_id in fact_ids:
        edge = graph.factual_edges[edge_id]
        link(edge.subject, edge.object)
    for edge_id in image_ids:
        edge = graph.image_edges[edge_id]
        link(edge.subject, edge.image_id)
    return adjacency


def shortest_path_lengths(adjacency: Dict[str, Set[str]], source: str) -> Dict[str, int]:
    distances = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def is_connected(adjacency: Dict[str, Set[str]]) -> bool:
    if not adjacency:
        return False
    start_node = next(iter(adjacency))
    return len(shortest_path_lengths(adjacency, start_node)) == len(adjacency)


def diameter(adjacency: Dict[str, Set[str]]) -> int:
    """Maximum shortest-path distance between any two nodes (graph assumed connected)."""
    return max(
        max(shortest_path_lengths(adjacency, node).values()) for node in adjacency
    )


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------


@dataclass
class SampledSubgraph:
    mode: str
    seed_entity: str  # s
    total_budget: int  # B
    image_budget: int  # K
    factual_edge_ids: List[str]  # F
    image_edge_ids: List[str]  # I
    diameter: int


@dataclass
class SamplingResult:
    subgraphs: List[SampledSubgraph]  # S_m
    attempts: int
    rejections: Counter


def sample_subgraphs(
    graph: MultimodalGraph,  # G = (V, E_f ∪ E_i), with image table M
    mode: str,  # m
    config: ModeConfig,  # θ_m
    target_count: int,  # T_m
    attempt_multiplier: int,  # α
    rng: random.Random,
    factual_adjacency: Optional[Dict[str, List[Tuple[str, str]]]] = None,  # A_f
    image_edges_by_entity: Optional[Dict[str, List[str]]] = None,  # B(·)
    known_signatures: Optional[Set[Tuple[str, ...]]] = None,  # pre-seeds D when resuming
) -> SamplingResult:
    accepted_subgraphs: List[SampledSubgraph] = []  # S_m
    seen_signatures: Set[Tuple[str, ...]] = set(known_signatures or ())  # D
    rejections: Counter = Counter()

    # Indexes can be passed in so they are built once when sampling several modes.
    if factual_adjacency is None:
        factual_adjacency = build_factual_adjacency(graph.factual_edges)
    if image_edges_by_entity is None:
        image_edges_by_entity = build_image_edges_by_entity(
            graph.image_edges, graph.image_table
        )

    # U: entities with at least one available image and at least one factual neighbor
    eligible_seeds = sorted(
        entity
        for entity, neighbors in factual_adjacency.items()
        if neighbors and image_edges_by_entity.get(entity)
    )
    if not eligible_seeds:
        rejections["no_eligible_seeds"] += 1
        return SamplingResult(accepted_subgraphs, 0, rejections)

    max_attempts = attempt_multiplier * target_count  # α · T_m
    attempts = 0
    for _ in range(max_attempts):
        if len(accepted_subgraphs) >= target_count:
            break
        attempts += 1

        total_budget = rng.randint(config.min_total_edges, config.max_total_edges)  # B
        if total_budget - config.min_factual_edges < config.min_image_entities:
            rejections["budget_too_small"] += 1
            continue

        image_budget = rng.randint(  # K
            config.min_image_entities,
            min(config.max_image_entities, total_budget - config.min_factual_edges),
        )
        seed_entity = rng.choice(eligible_seeds)  # s
        selected_fact_ids = random_bfs_facts(  # F
            seed_entity,
            factual_adjacency,
            total_budget - image_budget,
            config.max_fact_depth,
            rng,
        )
        if len(selected_fact_ids) < config.min_factual_edges:
            rejections["too_few_facts"] += 1
            continue

        # C: entities of V(F) that have at least one available image
        entities_in_facts: Set[str] = set()
        for edge_id in selected_fact_ids:
            edge = graph.factual_edges[edge_id]
            entities_in_facts.update((edge.subject, edge.object))
        image_candidate_entities = sorted(
            entity for entity in entities_in_facts if image_edges_by_entity.get(entity)
        )
        if len(image_candidate_entities) < config.min_image_entities:
            rejections["too_few_image_entities"] += 1
            continue

        rng.shuffle(image_candidate_entities)
        entities_to_illustrate = image_candidate_entities[
            : min(image_budget, len(image_candidate_entities))
        ]
        selected_image_ids = [  # I: one random has_image edge per retained entity
            rng.choice(image_edges_by_entity[entity]) for entity in entities_to_illustrate
        ]

        total_edges = len(selected_fact_ids) + len(selected_image_ids)  # |S|, S = F ∪ I
        if total_edges < config.min_total_edges or total_edges > total_budget:
            rejections["edge_count_out_of_range"] += 1
            continue

        signature = tuple(sorted(selected_fact_ids + selected_image_ids))  # σ
        if signature in seen_signatures:
            rejections["duplicate"] += 1
            continue
        seen_signatures.add(signature)  # recorded before the structural checks, as in the paper

        subgraph_adjacency = build_subgraph_adjacency(
            selected_fact_ids, selected_image_ids, graph
        )
        if not is_connected(subgraph_adjacency):
            rejections["disconnected"] += 1
            continue

        subgraph_diameter = diameter(subgraph_adjacency)
        if config.min_diameter is not None and subgraph_diameter < config.min_diameter:
            rejections["diameter_too_small"] += 1
            continue

        accepted_subgraphs.append(
            SampledSubgraph(
                mode=mode,
                seed_entity=seed_entity,
                total_budget=total_budget,
                image_budget=image_budget,
                factual_edge_ids=selected_fact_ids,
                image_edge_ids=selected_image_ids,
                diameter=subgraph_diameter,
            )
        )

    return SamplingResult(accepted_subgraphs, attempts, rejections)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def subgraph_to_record(
    subgraph: SampledSubgraph,
    graph: MultimodalGraph,
    index: int,
    out_degree: RelationDegrees,
    in_degree: RelationDegrees,
) -> dict:
    """Resolve edge ids into readable triples and image paths for QA generation.

    Each fact edge gets the relation degrees of its endpoints in the full graph.
    """
    record = asdict(subgraph)
    record["subgraph_id"] = f"{subgraph.mode}_{index:05d}"
    record["factual_edges"] = []
    for edge_id in subgraph.factual_edge_ids:
        edge = graph.factual_edges[edge_id]
        edge_record = asdict(edge)
        edge_record["out_degree"] = out_degree[(edge.subject, edge.relation)]
        edge_record["in_degree"] = in_degree[(edge.object, edge.relation)]
        record["factual_edges"].append(edge_record)
    record["image_edges"] = []
    for edge_id in subgraph.image_edge_ids:
        edge = graph.image_edges[edge_id]
        edge_record = asdict(edge)
        edge_record["image_path"] = str(graph.image_table[edge.image_id].relative_to(REPO_ROOT))
        record["image_edges"].append(edge_record)
    return record


def load_existing_subgraphs(output_path: Path) -> Tuple[int, Set[Tuple[str, ...]]]:
    """Count subgraphs already stored for a mode and rebuild their edge-id signatures."""
    if not output_path.exists():
        return 0, set()
    count = 0
    signatures: Set[Tuple[str, ...]] = set()
    with open(output_path, encoding="utf-8") as existing_file:
        for line in existing_file:
            if not line.strip():
                continue
            record = json.loads(line)
            count += 1
            signatures.add(
                tuple(sorted(record["factual_edge_ids"] + record["image_edge_ids"]))
            )
    return count, signatures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "qa_generation_outputs" / "DB15K" / "subgraphs")
    parser.add_argument(
        "--modes", nargs="+", choices=sorted(MODE_CONFIGS), default=list(MODE_CONFIGS)
    )
    parser.add_argument("--target-count", type=int, default=100)  # T_m
    parser.add_argument("--attempt-multiplier", type=int, default=10)  # α
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the subgraphs already stored per mode and append new ones until "
        "the file holds --target-count of them (without --resume the files are overwritten)",
    )
    args = parser.parse_args()

    graph = load_db15k(args.data_dir)
    factual_adjacency = build_factual_adjacency(graph.factual_edges)
    image_edges_by_entity = build_image_edges_by_entity(graph.image_edges, graph.image_table)
    out_degree, in_degree = count_relation_degrees(graph.factual_edges)
    print(
        f"Loaded {len(graph.factual_edges)} factual edges, {len(graph.image_edges)} image edges, "
        f"{len(image_edges_by_entity)} entities with images"
    )

    rng = random.Random(args.random_seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        output_path = args.output_dir / f"{mode}.jsonl"
        existing_count, known_signatures = (
            load_existing_subgraphs(output_path) if args.resume else (0, set())
        )
        missing_count = args.target_count - existing_count
        if missing_count <= 0:
            print(f"{mode}: already holds {existing_count} subgraphs, nothing to add")
            continue

        # A resumed run must not replay the draws that produced the stored subgraphs,
        # or every candidate would be rejected as a duplicate. Deriving the generator from
        # the count already stored keeps each resume reproducible but on a fresh stream.
        mode_rng = (
            random.Random(f"{args.random_seed}-{mode}-{existing_count}")
            if args.resume
            else rng
        )
        result = sample_subgraphs(
            graph,
            mode,
            MODE_CONFIGS[mode],
            missing_count,
            args.attempt_multiplier,
            mode_rng,
            factual_adjacency,
            image_edges_by_entity,
            known_signatures,
        )
        with open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_file:
            for index, subgraph in enumerate(result.subgraphs, start=existing_count):
                record = subgraph_to_record(subgraph, graph, index, out_degree, in_degree)
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"{mode}: added {len(result.subgraphs)}/{missing_count} to {existing_count} existing "
            f"in {result.attempts} attempts; rejections={dict(result.rejections)} -> {output_path}"
        )


if __name__ == "__main__":
    main()
