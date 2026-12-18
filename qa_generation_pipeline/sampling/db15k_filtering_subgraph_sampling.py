"""Subgraph sampling on DB15K for filtering questions.

A filtering question asks which members of a graph-defined group satisfy a factual condition,
with the group anchored to a visually described source entity:
  Which [candidates] connected through [relation] to [visually described source] satisfy
  [condition on a shared attribute]?

Unlike db15k_point_subgraph_sampling.py there is no random BFS. Each subgraph is built
deterministically from a candidate group (s, r, d):
  - s is a source entity with at least one available image (one has_image edge is kept);
  - r is one factual relation and d its traversal direction ("out": s is the subject and the
    candidates are objects; "in": the candidates are subjects and s is the object);
  - the candidate set is every distinct entity reached from s through r in direction d, built
    before any attribute is examined, so attribute availability never decides membership.

Each group is checked against every DB15K attribute a with a kind (see `attribute_kinds`; the exact
same attribute identifier for every candidate; related fields such as birthDate and birthYear
are never merged). An attribute is eligible for the group only if:
  1. the group has at least MIN_CANDIDATES candidates;
  2. every candidate has exactly one usable value for a (missing, unparseable or conflicting
     values reject the whole combination; candidates are never dropped to make it eligible);
  3. for every candidate, the related fields in RELATED_FIELDS agree with that value (e.g. a
     birthDate in 1962 next to a birthYear of 1981 rejects the combination). Agreeing related
     fields are recorded as equivalent supporting evidence;
  4. at least one condition (see `candidate_conditions`) is satisfied by at least one candidate
     and failed by at least one.

Values are kept exactly as stored in DB15K (no unit conversion).
Conditions are of two kinds:
  - "<" / ">": the threshold lies strictly between two candidate values, so no candidate sits
    on the boundary. For dates the threshold is a whole year that no candidate has, so date
    precision never affects the decision and an agreeing year-only field gives the same one.
    Avoiding boundary values is a conservative sampling choice, not a rule of filtering.
  - "=": for every kind; the value is one observed for some but not all candidates. For
    dates it is either the same year or the exact stored day.
Each attribute's kind comes from its datatype in DB15K (see `attribute_kinds`).

A group is sampled only if at least one attribute is eligible, and each group gives exactly
one record. The record lists every eligible attribute with each candidate's value and the
conditions that split the candidates; no attribute, condition or gold answer is chosen here.
The question generator picks the attribute and condition, and the gold answer is then
computed in code over the complete candidate set. Completeness is relative to DB15K, which
is a subset of DBpedia.

Graph loading, the rdf:type / rdfs:seeAlso exclusion and the base record format (including
the out_degree / in_degree of each fact edge) are shared with subgraph_sampling.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from subgraph_sampling import (
    DEFAULT_DATA_DIR,
    EXCLUDED_RELATIONS,
    REPO_ROOT,
    MultimodalGraph,
    SampledSubgraph,
    build_image_edges_by_entity,
    build_subgraph_adjacency,
    count_relation_degrees,
    diameter,
    load_db15k,
    subgraph_to_record,
)

MODE = "filtering_questions"

DBO = "http://dbpedia.org/ontology/"
MIN_CANDIDATES = 2

# Every DB15K attribute is a candidate filtering attribute. How it is compared ("kind") follows
# the XSD datatype stored for it in DB15K_NumericalTriples.txt (the most common one, if mixed;
# the few BC dates stored without a datatype are still parsed as dates):
#   "date": xsd:date, compared by year or exact day;  "year": xsd:gYear;
#   "number": xsd:integer, xsd:double, xsd:float, compared numerically.
# DB15K stores identifiers (imdbId, areaCode, ...) as integers, so they are numbers here. The
# DBpedia ontology types some of these as strings; source_knowledge_graphs/dbpedia_ontology/ holds those ranges
# for reference only, they are not used. The "code" kind (equality only, compared as text) is
# kept for any string-typed attribute, but DB15K currently has none.
XSD = "http://www.w3.org/2001/XMLSchema#"
TYPE_KINDS: Dict[str, str] = {
    XSD + "date": "date",
    XSD + "gYear": "year",
    XSD + "string": "code",
    **{XSD + name: "number" for name in (
        "double", "float", "decimal", "integer", "int", "long", "nonNegativeInteger",
        "positiveInteger", "nonPositiveInteger", "negativeInteger",
    )},
}


def kind_of_type(type_uri: Optional[str]) -> Optional[str]:
    return TYPE_KINDS.get(type_uri) if type_uri is not None else None


def attribute_kinds(attributes: "AttributeTable") -> Dict[str, str]:
    """Attribute URI -> kind from its stored DB15K datatype, for every attribute with a kind."""
    stored_types: Dict[str, Counter] = {}
    for entity_attributes in attributes.values():
        for attribute, values in entity_attributes.items():
            stored_types.setdefault(attribute, Counter()).update(
                v.datatype for v in values if v.datatype is not None
            )
    kinds: Dict[str, str] = {}
    for attribute, types in sorted(stored_types.items()):
        kind = kind_of_type(types.most_common(1)[0][0]) if types else None
        if kind is not None:
            kinds[attribute] = kind
    return kinds


# Reviewed mapping of fields that state the same fact. Used only to check consistency: an
# attribute is never filled or replaced from a related field. All pairs agree at year level.
RELATED_FIELDS: Dict[str, Tuple[str, ...]] = {
    DBO + "birthDate": (DBO + "birthYear",),
    DBO + "birthYear": (DBO + "birthDate",),
    DBO + "deathDate": (DBO + "deathYear",),
    DBO + "deathYear": (DBO + "deathDate",),
    DBO + "foundingDate": (DBO + "foundingYear",),
    DBO + "foundingYear": (DBO + "foundingDate",),
    DBO + "activeYearsStartYear": (DBO + "activeYearsStartDate",),
    DBO + "activeYearsEndYear": (DBO + "activeYearsEndDate",),
}

# Kinds asked about with equality ("born in 1970", "population of 3792621", "area code 212").
# Dates allow two kinds of "=": the same year (granularity "year") or the exact stored day
# (granularity "day", "born on 1962-03-12").
EQUALITY_KINDS = frozenset({"date", "year", "number", "code"})
# Kinds asked about with < and >.
ORDERED_KINDS = frozenset({"date", "year", "number"})

DATE_PATTERN = re.compile(r"(-?\d+)-(\d{1,2})-(\d{1,2})")
YEAR_PATTERN = re.compile(r"-?\d+")
LITERAL_LINE_PATTERN = re.compile(
    r'<([^>]*)>\s+<([^>]*)>\s+(?:"([^"]*)"\^\^<([^>]*)>|(\S+))\s*\.?\s*'
)


# ---------------------------------------------------------------------------
# Literal attributes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiteralValue:
    raw: str  # value exactly as stored in DB15K_NumericalTriples.txt
    datatype: Optional[str]  # XSD datatype URI; None for the few lines stored without one


# entity -> attribute -> distinct stored values
AttributeTable = Dict[str, Dict[str, List[LiteralValue]]]


def load_attributes(data_dir: Path = DEFAULT_DATA_DIR) -> AttributeTable:
    """Read every literal triple; exact duplicate values are stored once."""
    attributes: AttributeTable = {}
    with open(data_dir / "DB15K_NumericalTriples.txt", encoding="utf-8") as literal_file:
        for line_number, line in enumerate(literal_file, start=1):
            if not line.strip():
                continue
            match = LITERAL_LINE_PATTERN.fullmatch(line.strip())
            if match is None:
                raise ValueError(f"Malformed literal triple on line {line_number}: {line!r}")
            entity, attribute, quoted_value, datatype, bare_value = match.groups()
            value = LiteralValue(quoted_value if quoted_value is not None else bare_value, datatype)
            values = attributes.setdefault(entity, {}).setdefault(attribute, [])
            if value not in values:
                values.append(value)
    return attributes


Comparable = Union[int, float, str]  # str only for codes


def comparison_value(raw: str, kind: str) -> Optional[Comparable]:
    """The value used in conditions (the year for dates and years), or None if unparseable."""
    if kind == "date":
        match = DATE_PATTERN.fullmatch(raw)
        return int(match.group(1)) if match else None
    if kind == "year":
        return int(raw) if YEAR_PATTERN.fullmatch(raw) else None
    if kind == "code":
        return raw.strip() or None  # compared as the stored text
    try:
        number = float(raw)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def day_of(raw: str) -> Optional[str]:
    """A stored date as a zero-padded "YYYY-MM-DD" (sign kept for BC), or None if not a date."""
    match = DATE_PATTERN.fullmatch(raw.strip())
    if match is None:
        return None
    year, month, day = match.groups()
    sign = "-" if year.startswith("-") else ""
    return f"{sign}{int(year.lstrip('-')):04d}-{int(month):02d}-{int(day):02d}"


def year_of(raw: str) -> Optional[int]:
    """Year stated by a date or year literal, for the related-field consistency check."""
    match = DATE_PATTERN.fullmatch(raw)
    if match:
        return int(match.group(1))
    return int(raw) if YEAR_PATTERN.fullmatch(raw) else None


# ---------------------------------------------------------------------------
# Candidate groups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateGroup:
    source: str  # s
    relation: str  # r
    direction: str  # d: "out" (s is the subject) or "in" (s is the object)
    candidates: Tuple[str, ...]  # every distinct entity reached from s through r in direction d
    fact_edge_ids: Tuple[str, ...]  # every edge of r incident to s in direction d


def build_candidate_groups(
    graph: MultimodalGraph, image_edges_by_entity: Dict[str, List[str]]
) -> List[CandidateGroup]:
    """All (source, relation, direction) groups whose source has an image, in a fixed order."""
    edges_by_group: Dict[Tuple[str, str, str], List[str]] = {}
    for edge in graph.factual_edges.values():
        if edge.relation in EXCLUDED_RELATIONS:
            continue
        edges_by_group.setdefault((edge.subject, edge.relation, "out"), []).append(edge.edge_id)
        edges_by_group.setdefault((edge.object, edge.relation, "in"), []).append(edge.edge_id)

    groups: List[CandidateGroup] = []
    for (source, relation, direction), edge_ids in sorted(edges_by_group.items()):
        if not image_edges_by_entity.get(source):
            continue
        candidates: List[str] = []
        for edge_id in edge_ids:
            edge = graph.factual_edges[edge_id]
            candidate = edge.object if direction == "out" else edge.subject
            if candidate not in candidates:
                candidates.append(candidate)
        groups.append(
            CandidateGroup(source, relation, direction, tuple(candidates), tuple(edge_ids))
        )
    return groups


# ---------------------------------------------------------------------------
# Eligibility and conditions
# ---------------------------------------------------------------------------


@dataclass
class EligibleCombination:
    group: CandidateGroup
    attribute: str
    kind: str
    candidate_values: Dict[str, LiteralValue]  # the single stored value of each candidate
    comparison_values: Dict[str, Comparable]
    related_field_checks: List[dict]  # agreeing related fields (equivalent evidence)
    conditions: List[dict]  # every condition that splits the candidates


def check_combination(
    group: CandidateGroup,
    attribute: str,
    kind: str,
    attributes: AttributeTable,
) -> Tuple[Optional[EligibleCombination], Optional[str]]:
    """Returns the eligible combination, or None and the rejection reason."""
    candidate_values: Dict[str, LiteralValue] = {}
    comparison_values: Dict[str, Comparable] = {}
    for candidate in group.candidates:
        values = attributes.get(candidate, {}).get(attribute, [])
        if not values:
            return None, "missing_value"
        parsed = {comparison_value(value.raw, kind) for value in values}
        if None in parsed:
            return None, "unparseable_value"
        if len(values) > 1:
            return None, "conflicting_values"
        candidate_values[candidate] = values[0]
        comparison_values[candidate] = parsed.pop()

    related_field_checks: List[dict] = []
    for candidate in group.candidates:
        candidate_year = year_of(candidate_values[candidate].raw)
        for related_field in RELATED_FIELDS.get(attribute, ()):
            related_values = attributes.get(candidate, {}).get(related_field, [])
            if not related_values:
                continue
            if any(year_of(value.raw) != candidate_year for value in related_values):
                return None, "related_field_conflict"
            related_field_checks.append({
                "entity": candidate,
                "field": related_field,
                "values": [value.raw for value in related_values],
                "consistent": True,
            })

    day_values = (
        [day_of(candidate_values[c].raw) for c in group.candidates] if kind == "date" else None
    )
    conditions = candidate_conditions(list(comparison_values.values()), kind, day_values)
    if not conditions:
        return None, "no_splitting_condition"
    return (
        EligibleCombination(
            group, attribute, kind, candidate_values, comparison_values,
            related_field_checks, conditions,
        ),
        None,
    )


def round_threshold_between(low: Comparable, high: Comparable, min_exponent: int) -> Optional[Comparable]:
    """The value strictly between low and high with the fewest significant digits.

    Searches multiples of 10^k from the largest k down to 10^min_exponent; None if none fits.
    """
    largest = max(abs(low), abs(high), 1)
    for exponent in range(int(math.floor(math.log10(largest))) + 1, min_exponent - 1, -1):
        step = 10 ** exponent
        threshold = (math.floor(low / step) + 1) * step
        if low < threshold < high:
            return int(threshold) if exponent >= 0 else round(threshold, -exponent)
    return None


def candidate_conditions(
    values: List[Comparable], kind: str, day_values: Optional[List[str]] = None
) -> List[dict]:
    """Every condition satisfied by at least one candidate and failed by at least one.

    "<" and ">" use a threshold strictly between two candidate values (a whole year for dates
    and years), so no candidate sits on the boundary. "=" (year, number and code attributes) uses a
    value observed for some but not all candidates; with at least two distinct values every
    observed value qualifies.
    """
    conditions: List[dict] = []
    if kind == "date" and day_values is not None:
        distinct_days = sorted(set(day_values))
        if len(distinct_days) >= 2:  # then every observed day is held by some but not all
            for day in distinct_days:
                conditions.append({"operator": "=", "value": day, "granularity": "day"})
    distinct_values = sorted(set(values))
    if len(distinct_values) < 2:
        return conditions

    min_exponent = -2 if kind == "number" and any(
        not float(value).is_integer() for value in distinct_values
    ) else 0
    granularity = "year" if kind in ("date", "year") else "value"
    for low, high in zip(distinct_values, distinct_values[1:]) if kind in ORDERED_KINDS else ():
        threshold = round_threshold_between(low, high, min_exponent)
        if threshold is None:
            continue
        for operator in ("<", ">"):
            conditions.append(
                {"operator": operator, "value": threshold, "granularity": granularity}
            )
    if kind in EQUALITY_KINDS:
        for value in distinct_values:  # any value is held by some but not all candidates
            conditions.append({"operator": "=", "value": value, "granularity": granularity})
    return conditions


def satisfies(value: Comparable, condition: dict, day_value: Optional[str] = None) -> bool:
    """value is the comparison value (the year for dates); day_value is the "YYYY-MM-DD" of a
    date, used only by exact-day conditions."""
    operator, threshold = condition["operator"], condition["value"]
    if condition.get("granularity") == "day":
        return day_value is not None and day_value == threshold
    if operator == "<":
        return value < threshold
    if operator == ">":
        return value > threshold
    return value == threshold


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def group_signature(source: str, relation: str, direction: str) -> Tuple[str, ...]:
    return (source, relation, direction)


@dataclass
class FilteringSamplingResult:
    records: List[dict]
    eligible_count: int  # eligible groups before removing those already stored
    rejections: Counter


def attribute_entry(combination: EligibleCombination) -> dict:
    """One eligible attribute of a group: every candidate's value and the splitting conditions."""
    return {
        "attribute": combination.attribute,
        "value_kind": combination.kind,
        "candidate_values": {
            candidate: {
                "value": combination.candidate_values[candidate].raw,
                "datatype": combination.candidate_values[candidate].datatype,
                "comparison_value": combination.comparison_values[candidate],
                **({"day_value": day_of(combination.candidate_values[candidate].raw)}
                   if combination.kind == "date" else {}),
            }
            for candidate in combination.group.candidates
        },
        "conditions": combination.conditions,
        "related_field_checks": combination.related_field_checks,
    }


def sample_filtering_subgraphs(
    graph: MultimodalGraph,
    attributes: AttributeTable,
    target_count: int,
    rng: random.Random,
    start_index: int,
    out_degree: Counter,
    in_degree: Counter,
    image_edges_by_entity: Optional[Dict[str, List[str]]] = None,
    known_signatures: Optional[Set[Tuple[str, ...]]] = None,  # groups already stored
    max_candidates: Optional[int] = None,  # larger groups are skipped whole; None: no cap
) -> FilteringSamplingResult:
    """Enumerate every group with at least one eligible attribute, then draw without replacement.

    For each drawn group, one image of the source is chosen at random. Every eligible attribute
    is stored; the attribute and condition are left to the question generator.
    """
    rejections: Counter = Counter()
    kinds = attribute_kinds(attributes)
    if image_edges_by_entity is None:
        image_edges_by_entity = build_image_edges_by_entity(graph.image_edges, graph.image_table)

    eligible: List[Tuple[CandidateGroup, List[EligibleCombination]]] = []
    for group in build_candidate_groups(graph, image_edges_by_entity):
        if len(group.candidates) < MIN_CANDIDATES:
            rejections["too_few_candidates"] += 1
            continue
        if max_candidates is not None and len(group.candidates) > max_candidates:
            rejections["too_many_candidates"] += 1
            continue
        combinations: List[EligibleCombination] = []
        for attribute, kind in kinds.items():
            combination, reason = check_combination(group, attribute, kind, attributes)
            if combination is None:
                if reason != "missing_value":  # missing values are the norm, not worth counting
                    rejections[reason] += 1
                continue
            combinations.append(combination)
        if combinations:
            eligible.append((group, combinations))
        else:
            rejections["no_eligible_attribute"] += 1

    known_signatures = known_signatures or set()
    pool = [
        (group, combinations) for group, combinations in eligible
        if group_signature(group.source, group.relation, group.direction) not in known_signatures
    ]
    rejections["already_stored"] = len(eligible) - len(pool)
    rng.shuffle(pool)

    records: List[dict] = []
    for index, (group, combinations) in enumerate(pool[:target_count], start=start_index):
        image_edge_id = rng.choice(image_edges_by_entity[group.source])
        fact_edge_ids = list(group.fact_edge_ids)
        subgraph = SampledSubgraph(
            mode=MODE,
            seed_entity=group.source,
            total_budget=len(fact_edge_ids) + 1,  # no budget is drawn: the subgraph is exact
            image_budget=1,
            factual_edge_ids=fact_edge_ids,
            image_edge_ids=[image_edge_id],
            diameter=diameter(build_subgraph_adjacency(fact_edge_ids, [image_edge_id], graph)),
        )
        record = subgraph_to_record(subgraph, graph, index, out_degree, in_degree)
        record["attributes"] = [
            {
                "entity": candidate,
                "attribute": combination.attribute,
                "value": combination.candidate_values[candidate].raw,
                "datatype": combination.candidate_values[candidate].datatype,
            }
            for combination in combinations
            for candidate in group.candidates
        ]
        record["filter"] = {
            "relation": group.relation,
            "direction": group.direction,
            "candidates": list(group.candidates),
            "candidate_set_complete": True,  # relative to DB15K
            "eligible_attributes": [attribute_entry(combination) for combination in combinations],
        }
        records.append(record)

    return FilteringSamplingResult(records, len(eligible), rejections)


def load_existing_groups(output_path: Path) -> Tuple[int, Set[Tuple[str, ...]]]:
    """Count records already stored and rebuild their group signatures."""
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
            signatures.add(group_signature(
                record["seed_entity"], record["filter"]["relation"], record["filter"]["direction"],
            ))
    return count, signatures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "qa_generation_outputs" / "DB15K" / "subgraphs")
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the subgraphs already stored and append new ones until the file holds "
        "--target-count of them (without --resume the file is overwritten)",
    )
    args = parser.parse_args()

    graph = load_db15k(args.data_dir)
    attributes = load_attributes(args.data_dir)
    image_edges_by_entity = build_image_edges_by_entity(graph.image_edges, graph.image_table)
    out_degree, in_degree = count_relation_degrees(graph.factual_edges)
    print(
        f"Loaded {len(graph.factual_edges)} factual edges, {len(graph.image_edges)} image edges, "
        f"{len(image_edges_by_entity)} entities with images, {len(attributes)} entities with "
        f"literal attributes"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{MODE}.jsonl"
    existing_count, known_signatures = (
        load_existing_groups(output_path) if args.resume else (0, set())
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
    result = sample_filtering_subgraphs(
        graph,
        attributes,
        missing_count,
        rng,
        existing_count,
        out_degree,
        in_degree,
        image_edges_by_entity,
        known_signatures,
    )
    with open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_file:
        for record in result.records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"{MODE}: added {len(result.records)}/{missing_count} to {existing_count} existing "
        f"from {result.eligible_count} eligible groups; "
        f"rejections={dict(result.rejections)} -> {output_path}"
    )


if __name__ == "__main__":
    main()
