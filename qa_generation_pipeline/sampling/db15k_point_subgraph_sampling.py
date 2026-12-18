"""Single-image subgraph sampling on DB15K for point queries.

Same sampling approach as subgraph_sampling.py (Algorithm 1 of CrossModalQA, adapted to
DB15K), with one difference: the only image in a subgraph is one has_image edge of the
seed entity. Seeds are drawn from entities that have at least one available image, a
randomized BFS from the seed collects the factual edges, and no other entity is
illustrated, so every subgraph contains exactly one image.

Graph loading, the rdf:type / rdfs:seeAlso exclusion, the structural checks and the saved
record format (including the out_degree / in_degree of each fact edge) are shared with
subgraph_sampling.py.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from subgraph_sampling import (
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    MultimodalGraph,
    SampledSubgraph,
    SamplingResult,
    build_factual_adjacency,
    build_image_edges_by_entity,
    build_subgraph_adjacency,
    count_relation_degrees,
    diameter,
    is_connected,
    load_db15k,
    load_existing_subgraphs,
    random_bfs_facts,
    subgraph_to_record,
)

MODE = "point_questions"


@dataclass(frozen=True)
class PointQueryConfig:
    """Sampling configuration for point-query subgraphs (always one image, on the seed)."""

    min_total_edges: int  # lower end of the total edge budget range, the image edge included
    max_total_edges: int  # upper end of the total edge budget range, the image edge included
    min_factual_edges: int
    max_fact_depth: int  # max BFS depth (in hops from the seed) of factual expansion
    min_diameter: Optional[int]  # lower bound on subgraph hop count; None disables the check


# Parameters used for the benchmark's point questions. With only the seed illustrated, the BFS
# usually fills the budget near the seed, so diameters are mostly 2-4 (5 or more is rare).
POINT_QUERY_CONFIG = PointQueryConfig(
    min_total_edges=10, max_total_edges=25, min_factual_edges=6,
    max_fact_depth=7, min_diameter=3,
)


def sample_point_query_subgraphs(
    graph: MultimodalGraph,
    config: PointQueryConfig,
    target_count: int,
    attempt_multiplier: int,
    rng: random.Random,
    factual_adjacency: Optional[Dict[str, List[Tuple[str, str]]]] = None,
    image_edges_by_entity: Optional[Dict[str, List[str]]] = None,
    known_signatures: Optional[Set[Tuple[str, ...]]] = None,  # pre-seeds D when resuming
) -> SamplingResult:
    accepted_subgraphs: List[SampledSubgraph] = []
    seen_signatures: Set[Tuple[str, ...]] = set(known_signatures or ())  # D
    rejections: Counter = Counter()

    if factual_adjacency is None:
        factual_adjacency = build_factual_adjacency(graph.factual_edges)
    if image_edges_by_entity is None:
        image_edges_by_entity = build_image_edges_by_entity(
            graph.image_edges, graph.image_table
        )

    # entities with at least one available image and at least one factual neighbor
    eligible_seeds = sorted(
        entity
        for entity, neighbors in factual_adjacency.items()
        if neighbors and image_edges_by_entity.get(entity)
    )
    if not eligible_seeds:
        rejections["no_eligible_seeds"] += 1
        return SamplingResult(accepted_subgraphs, 0, rejections)

    image_budget = 1  # K: only the seed is illustrated
    max_attempts = attempt_multiplier * target_count
    attempts = 0
    for _ in range(max_attempts):
        if len(accepted_subgraphs) >= target_count:
            break
        attempts += 1

        total_budget = rng.randint(config.min_total_edges, config.max_total_edges)  # B
        if total_budget - image_budget < config.min_factual_edges:
            rejections["budget_too_small"] += 1
            continue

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

        selected_image_ids = [rng.choice(image_edges_by_entity[seed_entity])]  # I

        total_edges = len(selected_fact_ids) + len(selected_image_ids)
        if total_edges < config.min_total_edges or total_edges > total_budget:
            rejections["edge_count_out_of_range"] += 1
            continue

        signature = tuple(sorted(selected_fact_ids + selected_image_ids))  # σ
        if signature in seen_signatures:
            rejections["duplicate"] += 1
            continue
        seen_signatures.add(signature)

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
                mode=MODE,
                seed_entity=seed_entity,
                total_budget=total_budget,
                image_budget=image_budget,
                factual_edge_ids=selected_fact_ids,
                image_edge_ids=selected_image_ids,
                diameter=subgraph_diameter,
            )
        )

    return SamplingResult(accepted_subgraphs, attempts, rejections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "qa_generation_outputs" / "DB15K" / "subgraphs")
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--attempt-multiplier", type=int, default=10)  # α
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the subgraphs already stored and append new ones until the file holds "
        "--target-count of them (without --resume the file is overwritten)",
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{MODE}.jsonl"
    existing_count, known_signatures = (
        load_existing_subgraphs(output_path) if args.resume else (0, set())
    )
    missing_count = args.target_count - existing_count
    if missing_count <= 0:
        print(f"{MODE}: already holds {existing_count} subgraphs, nothing to add")
        return

    # A resumed run gets a fresh but reproducible stream, as in subgraph_sampling.py.
    rng = (
        random.Random(f"{args.random_seed}-{MODE}-{existing_count}")
        if args.resume
        else random.Random(args.random_seed)
    )
    result = sample_point_query_subgraphs(
        graph,
        POINT_QUERY_CONFIG,
        missing_count,
        args.attempt_multiplier,
        rng,
        factual_adjacency,
        image_edges_by_entity,
        known_signatures,
    )
    with open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_file:
        for index, subgraph in enumerate(result.subgraphs, start=existing_count):
            record = subgraph_to_record(subgraph, graph, index, out_degree, in_degree)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"{MODE}: added {len(result.subgraphs)}/{missing_count} to {existing_count} existing "
        f"in {result.attempts} attempts; rejections={dict(result.rejections)} -> {output_path}"
    )


if __name__ == "__main__":
    main()
