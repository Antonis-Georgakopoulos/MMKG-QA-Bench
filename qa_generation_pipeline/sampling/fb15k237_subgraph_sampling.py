"""Subgraph sampling on FB15K-237 for point and filtering questions.

The sampling algorithms are the DB15K ones, imported unchanged:
  - point_questions: db15k_point_subgraph_sampling.sample_point_query_subgraphs
    (randomized BFS from an illustrated seed, one image on the seed);
  - filtering_questions: db15k_filtering_subgraph_sampling.sample_filtering_subgraphs
    (deterministic (source, relation, direction) groups with a shared splitting attribute).

Only the loading is FB15K-237 specific:
  - FB15K_EntityTriples.txt: "<mid> <relation path> <mid> ." with bare tokens (no <URI>).
    Self-loops are dropped, as for DB15K. No relation is excluded (FB15K-237 has no
    rdf:type / rdfs:seeAlso).
  - FB15K_ImageIndex.txt + images/FBIMG*/: same layout as DB15K; index rows whose folder
    is missing are skipped.
  - FB15K_EntityNames.txt: "<mid>\t<name>". Every saved record gets an "entity_names" map
    (mid -> readable label) for the entities it mentions. The few names shared by several
    entities are made unique by appending the mid, e.g. "EMI (/m/01w5jwb)".
  - FB15K_NumericalTriples.txt: "<mid>\t<<attribute URI>>\t<number>", with no datatype.
    Each attribute's kind is assigned here (see `fb_attribute_kind`) and stored as a
    synthetic XSD datatype, so the DB15K filtering code compares it the same way:
      * dates are stored by Freebase as fractional years (1948.75 is late 1948). They become
        "year" values (the year, rounded down), so only year-level conditions exist; the
        original fractional value is kept in the record as "fb_raw_value".
      * identifier-like numbers (calling codes, ISO numbers, ...) become "code" values,
        compared with "=" only.
      * attributes that are not facts about the entity (popularity scores) are dropped.
      * everything else is a "number".

FB15K-237 is about three times denser than DB15K, so filtering groups are capped at
MAX_CANDIDATES candidates (larger groups are skipped, never truncated, so each gold answer
stays complete), and the point-query configuration is tuned separately below.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SAMPLING_DIR = Path(__file__).resolve().parent  # the DB15K samplers sit next to this file
sys.path.insert(0, str(SAMPLING_DIR))

from db15k_filtering_subgraph_sampling import (  # noqa: E402
    XSD,
    AttributeTable,
    LiteralValue,
    attribute_kinds,
    load_existing_groups,
    sample_filtering_subgraphs,
)
from db15k_point_subgraph_sampling import (  # noqa: E402
    PointQueryConfig,
    sample_point_query_subgraphs,
)
from subgraph_sampling import (  # noqa: E402
    REPO_ROOT,
    FactualEdge,
    ImageEdge,
    MultimodalGraph,
    build_factual_adjacency,
    build_image_edges_by_entity,
    count_relation_degrees,
    load_existing_subgraphs,
    subgraph_to_record,
)

DEFAULT_DATA_DIR = REPO_ROOT / "source_knowledge_graphs" / "FB15K-237"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "qa_generation_outputs" / "FB15K-237" / "subgraphs"

POINT_MODE = "point_questions"
FILTERING_MODE = "filtering_questions"
MODES = (POINT_MODE, FILTERING_MODE)

# Placeholders to tune, as for DB15K.
POINT_QUERY_CONFIG = PointQueryConfig(
    min_total_edges=10, max_total_edges=25, min_factual_edges=6,
    max_fact_depth=7, min_diameter=3,
)
MAX_CANDIDATES = 20


# ---------------------------------------------------------------------------
# Graph, names and images
# ---------------------------------------------------------------------------


def load_fb15k237(data_dir: Path = DEFAULT_DATA_DIR) -> MultimodalGraph:
    factual_edges: Dict[str, FactualEdge] = {}
    seen_triples: Set[Tuple[str, str, str]] = set()
    with open(data_dir / "FB15K_EntityTriples.txt", encoding="utf-8") as triples_file:
        for line_number, line in enumerate(triples_file, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) != 4 or tokens[3] != ".":
                raise ValueError(f"Malformed triple on line {line_number}: {line!r}")
            triple = (tokens[0], tokens[1], tokens[2])
            subject, relation, obj = triple
            if subject == obj or triple in seen_triples:
                continue
            seen_triples.add(triple)
            edge_id = f"f{len(factual_edges)}"
            factual_edges[edge_id] = FactualEdge(edge_id, subject, relation, obj)

    image_folders_by_entity: Dict[str, List[str]] = {}
    with open(data_dir / "FB15K_ImageIndex.txt", encoding="utf-8") as index_file:
        for line in index_file:
            if not line.strip():
                continue
            entity, folder_id = line.rstrip("\n").split("\t")
            image_folders_by_entity.setdefault(entity, []).append(folder_id)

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


def load_entity_names(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, str]:
    """mid -> unique readable label (shared names get the mid appended)."""
    names: Dict[str, str] = {}
    with open(data_dir / "FB15K_EntityNames.txt", encoding="utf-8") as names_file:
        for line in names_file:
            if not line.strip():
                continue
            mid, name = line.rstrip("\n").split("\t", 1)
            names[mid] = name.strip()
    name_counts = Counter(names.values())
    return {
        mid: f"{name} ({mid})" if name_counts[name] > 1 else name
        for mid, name in names.items()
    }


def record_entities(record: dict) -> List[str]:
    entities: Set[str] = {record["seed_entity"]}
    for edge in record["factual_edges"]:
        entities.update((edge["subject"], edge["object"]))
    for edge in record["image_edges"]:
        entities.add(edge["subject"])
    return sorted(entities)


def add_entity_names(record: dict, names: Dict[str, str]) -> dict:
    record["entity_names"] = {mid: names.get(mid, mid) for mid in record_entities(record)}
    return record


# ---------------------------------------------------------------------------
# Literal attributes
# ---------------------------------------------------------------------------

FB = "http://rdf.freebase.com/ns/"

# Freebase stores these dates as fractional years.
DATE_ATTRIBUTE_PATTERN = re.compile(
    r"date"  # date_of_birth, air_date_of_first_episode, date_dissolved, release_date, ...
    r"|(founded|established|\.opened|_started|_began|_ended|active_start|active_end"
    r"|career_start|career_end|ceased_operations|year_turned_pro|significant_year"
    r"|draft\.year|first_released|\.introduced|ruled_from|ruled_to|approximately"
    r"|places_(westward|eastward)\.(from|to)|tv_series_season\.from|first_occurance)$"
)
CODE_ATTRIBUTES = frozenset(FB + name for name in (
    "location.country.calling_code",
    "location.country.iso_numeric",
    "location.location.gns_ufi",
    "business.industry.naics_2007",
    "medicine.icd_9_cm_classification.code",
    "base.usnris.nris_listing.item_number",
    "location.uk_statistical_location.ons_code",
    "location.fr_department.code_insee",
    "biology.organism_classification.itis_tsn",
    "food.food.usda_equivalent",
))
EXCLUDED_ATTRIBUTES = frozenset(FB + name for name in (
    "base.popstra.sww_base.heat",  # popularity scores, not facts about the entity
    "base.popstra.sww_base.interest",
))


def fb_attribute_kind(attribute: str) -> Optional[str]:
    if attribute in EXCLUDED_ATTRIBUTES:
        return None
    if attribute in CODE_ATTRIBUTES:
        return "code"
    if DATE_ATTRIBUTE_PATTERN.search(attribute):
        return "year"
    return "number"


KIND_DATATYPES = {"year": XSD + "gYear", "code": XSD + "string", "number": XSD + "double"}


def as_literal(raw: str, kind: str) -> LiteralValue:
    number = float(raw)
    if kind == "year":
        return LiteralValue(str(math.floor(number)), KIND_DATATYPES[kind])
    if kind == "code":
        text = str(int(number)) if number.is_integer() else raw
        return LiteralValue(text, KIND_DATATYPES[kind])
    return LiteralValue(raw, KIND_DATATYPES[kind])


def load_fb_attributes(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[AttributeTable, Dict[Tuple[str, str], str]]:
    """AttributeTable in the DB15K shape, plus (entity, attribute) -> original stored value."""
    attributes: AttributeTable = {}
    fb_raw: Dict[Tuple[str, str], str] = {}
    with open(data_dir / "FB15K_NumericalTriples.txt", encoding="utf-8") as literal_file:
        for line_number, line in enumerate(literal_file, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3 or not (parts[1].startswith("<") and parts[1].endswith(">")):
                raise ValueError(f"Malformed literal triple on line {line_number}: {line!r}")
            entity, attribute, raw = parts[0], parts[1][1:-1], parts[2].strip()
            kind = fb_attribute_kind(attribute)
            if kind is None:
                continue
            value = as_literal(raw, kind)
            values = attributes.setdefault(entity, {}).setdefault(attribute, [])
            if value not in values:
                values.append(value)
            fb_raw[(entity, attribute)] = raw
    return attributes, fb_raw


def load_qa_attributes(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, List[Tuple[str, str]]]:
    """entity -> [(attribute URI, value)] as shown to the question generator.

    Same conversion as the filtering sampler: dates become years, codes lose a trailing ".0",
    excluded attributes are dropped, other numbers are kept as stored.
    """
    attributes, _ = load_fb_attributes(data_dir)
    return {
        entity: [
            (attribute, value.raw)
            for attribute, values in entity_attributes.items()
            for value in values
        ]
        for entity, entity_attributes in attributes.items()
    }


def add_fb_raw_values(record: dict, fb_raw: Dict[Tuple[str, str], str]) -> dict:
    for attribute_record in record["attributes"]:
        attribute_record["fb_raw_value"] = fb_raw[
            (attribute_record["entity"], attribute_record["attribute"])
        ]
    return record


# ---------------------------------------------------------------------------
# Sampling runs
# ---------------------------------------------------------------------------


def resumed_rng(args: argparse.Namespace, mode: str, existing_count: int) -> random.Random:
    # A resumed run gets a fresh but reproducible stream, as in subgraph_sampling.py.
    if args.resume:
        return random.Random(f"{args.random_seed}-{mode}-{existing_count}")
    return random.Random(f"{args.random_seed}-{mode}")


def run_point(args, graph, names, factual_adjacency, image_edges_by_entity, out_degree, in_degree):
    output_path = args.output_dir / f"{POINT_MODE}.jsonl"
    existing_count, known_signatures = (
        load_existing_subgraphs(output_path) if args.resume else (0, set())
    )
    missing_count = args.target_count - existing_count
    if missing_count <= 0:
        print(f"{POINT_MODE}: already holds {existing_count} subgraphs, nothing to add")
        return
    result = sample_point_query_subgraphs(
        graph, POINT_QUERY_CONFIG, missing_count, args.attempt_multiplier,
        resumed_rng(args, POINT_MODE, existing_count),
        factual_adjacency, image_edges_by_entity, known_signatures,
    )
    with open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_file:
        for index, subgraph in enumerate(result.subgraphs, start=existing_count):
            record = subgraph_to_record(subgraph, graph, index, out_degree, in_degree)
            output_file.write(json.dumps(add_entity_names(record, names), ensure_ascii=False) + "\n")
    print(
        f"{POINT_MODE}: added {len(result.subgraphs)}/{missing_count} to {existing_count} existing "
        f"in {result.attempts} attempts; rejections={dict(result.rejections)} -> {output_path}"
    )


def run_filtering(args, graph, names, image_edges_by_entity, out_degree, in_degree):
    attributes, fb_raw = load_fb_attributes(args.data_dir)
    kinds = attribute_kinds(attributes)
    print(
        f"{len(attributes)} entities with literal attributes; attribute kinds: "
        f"{dict(Counter(kinds.values()))}"
    )
    output_path = args.output_dir / f"{FILTERING_MODE}.jsonl"
    existing_count, known_signatures = (
        load_existing_groups(output_path) if args.resume else (0, set())
    )
    missing_count = args.target_count - existing_count
    if missing_count <= 0:
        print(f"{FILTERING_MODE}: already holds {existing_count} subgraphs, nothing to add")
        return
    result = sample_filtering_subgraphs(
        graph, attributes, missing_count, resumed_rng(args, FILTERING_MODE, existing_count),
        existing_count, out_degree, in_degree, image_edges_by_entity, known_signatures,
        max_candidates=args.max_candidates,
    )
    with open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_file:
        for record in result.records:
            record["filter"]["candidate_set_complete"] = True  # relative to FB15K-237
            record = add_fb_raw_values(add_entity_names(record, names), fb_raw)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"{FILTERING_MODE}: added {len(result.records)}/{missing_count} to {existing_count} "
        f"existing from {result.eligible_count} eligible groups; "
        f"rejections={dict(result.rejections)} -> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--attempt-multiplier", type=int, default=10)  # α, point questions only
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the subgraphs already stored per mode and append new ones until the file "
        "holds --target-count of them (without --resume the files are overwritten)",
    )
    args = parser.parse_args()

    graph = load_fb15k237(args.data_dir)
    names = load_entity_names(args.data_dir)
    factual_adjacency = build_factual_adjacency(graph.factual_edges)
    image_edges_by_entity = build_image_edges_by_entity(graph.image_edges, graph.image_table)
    out_degree, in_degree = count_relation_degrees(graph.factual_edges)
    print(
        f"Loaded {len(graph.factual_edges)} factual edges, {len(graph.image_edges)} image edges, "
        f"{len(image_edges_by_entity)} entities with images, {len(names)} entity names"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if POINT_MODE in args.modes:
        run_point(args, graph, names, factual_adjacency, image_edges_by_entity, out_degree, in_degree)
    if FILTERING_MODE in args.modes:
        run_filtering(args, graph, names, image_edges_by_entity, out_degree, in_degree)


if __name__ == "__main__":
    main()
