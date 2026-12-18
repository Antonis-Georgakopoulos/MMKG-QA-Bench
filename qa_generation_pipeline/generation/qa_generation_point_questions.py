"""Generate one point question per single-image subgraph with an LLM.

Follows qa_generation.py, specialised to prompts/DB15K/point_questions_prompt.txt. Subgraphs are
read from qa_generation_outputs/DB15K/subgraphs/point_questions.jsonl (written by
db15k_point_subgraph_sampling.py) and processed one at a time:
  1. the subgraph is rendered as text and inserted into the prompt template (placeholders
     {subgraph}, {images}, {attributes}); every fact edge is written as
     "edge ID | head | relation | tail | out=<n>, in=<n>", with the relation's out-degree of
     the head and in-degree of the tail in the full graph; {attributes} lists the numeric
     attributes that DB15K_NumericalTriples.txt holds for the subgraph's entities. The
     template carries its own output format, so no output-format.txt is appended;
  2. the prompt plus the subgraph's image are sent to a local Ollama model, an OpenAI model
     or a Claude model (chosen from the model name, see --provider);
  3. the returned JSON is checked against the subgraph: the chain is parsed into its edges,
     every edge id must exist, every hop must have fan-out one in the traversed direction,
     num_hops must match the chain, and the answer must match the target node or attribute.
     Failed checks are listed in validation_issues; the pair is kept either way.

Results are appended to qa_generation_outputs/DB15K/generated_questions/<model>/point_questions.jsonl.
Failed generations go to point_questions.errors.jsonl and subgraphs the model rejects
(status INVALID_SUBGRAPH) go to point_questions.invalid.jsonl. Generated and rejected
subgraphs are skipped on later runs, failed ones are retried.

FB15K-237 (--dataset fb15k237): subgraphs, data, prompt and outputs default to
qa_generation_outputs/FB15K-237/subgraphs, source_knowledge_graphs/FB15K-237, prompts/FB15K-237/point_questions_prompt.txt and
qa_generation_outputs/FB15K-237/generated_questions. Entities are shown to the model by name (the record's entity_names) and
relations exactly as stored in the graph, never shortened; attributes come from
FB15K_NumericalTriples.txt with dates given as years (see fb15k237_subgraph_sampling.py).

Examples:
  python qa_generation_pipeline/generation/qa_generation_point_questions.py --model gpt-5.6-sol --limit 3
  python qa_generation_pipeline/generation/qa_generation_point_questions.py --dataset fb15k237 \
      --model gpt-5.6-sol --limit 3
  python qa_generation_pipeline/generation/qa_generation_point_questions.py \
      --model claude-opus-5-5 --effort medium --limit 10
  python qa_generation_pipeline/generation/qa_generation_point_questions.py \
      --model gemma4:12b --subgraph-ids point_questions_00000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

# the samplers live in ../sampling
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampling"))

from db15k_point_subgraph_sampling import MODE
from qa_generation import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SUBGRAPH_DIR,
    INVALID_SENTINEL,
    PROMPTS_DIR,
    add_llm_arguments,
    append_jsonl,
    completed_subgraph_ids,
    encode_image,
    load_numerical_attributes,
    load_subgraphs,
    generate,
    make_client,
    parse_json_reply,
    uri_label,
)
from subgraph_sampling import DEFAULT_DATA_DIR, REPO_ROOT

MAX_HOPS = 2


@dataclass(frozen=True)
class Dataset:
    """How a dataset's entities and relations are shown to the model and read back."""

    name: str
    subgraph_dir: Path
    data_dir: Path
    output_dir: Path
    prompt_path: Path

    @property
    def is_fb(self) -> bool:
        return self.name == "fb15k237"

    def node(self, record: dict, uri: str) -> str:
        """Entity as written in the chain and in entity answers."""
        return record["entity_names"][uri] if self.is_fb else uri_label(uri)

    def shown(self, record: dict, uri: str) -> str:
        """Entity as written in the subgraph, images and attributes sections."""
        return record["entity_names"][uri] if self.is_fb else uri

    def relation(self, relation: str) -> str:
        """Relation as written in the chain: FB15K-237 relations are never shortened."""
        return relation if self.is_fb else uri_label(relation)


DATASETS: Dict[str, Dataset] = {
    "db15k": Dataset(
        "db15k", DEFAULT_SUBGRAPH_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR,
        PROMPTS_DIR / "DB15K" / "point_questions_prompt.txt",
    ),
    "fb15k237": Dataset(
        "fb15k237", REPO_ROOT / "qa_generation_outputs" / "FB15K-237" / "subgraphs",
        REPO_ROOT / "source_knowledge_graphs" / "FB15K-237", REPO_ROOT / "qa_generation_outputs" / "FB15K-237" / "generated_questions",
        PROMPTS_DIR / "FB15K-237" / "point_questions_prompt.txt",
    ),
}


def load_attributes(dataset: Dataset, data_dir: Path) -> Dict[str, List[Tuple[str, str]]]:
    if dataset.is_fb:
        from fb15k237_subgraph_sampling import load_qa_attributes
        return load_qa_attributes(data_dir)
    return load_numerical_attributes(data_dir)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def entity_uris(record: dict) -> List[str]:
    uris = set()
    for edge in record["factual_edges"]:
        uris.update((edge["subject"], edge["object"]))
    for edge in record["image_edges"]:
        uris.add(edge["subject"])
    return sorted(uris)


def render_subgraph(record: dict, dataset: Dataset) -> str:
    """Entities (by full ID; FB15K-237: by name with the ID), then fact and image edges in the
    format the prompt describes."""
    show = lambda uri: dataset.shown(record, uri)  # noqa: E731
    lines = ["Entities:"]
    if dataset.is_fb:
        lines += [f"- {show(uri)} (ID: {uri})" for uri in entity_uris(record)]
    else:
        lines += [f"- {uri}" for uri in entity_uris(record)]
    lines += ["", "Fact edges (edge ID | head | relation | tail | out=<number>, in=<number>):"]
    for edge in record["factual_edges"]:
        lines.append(
            f"- {edge['edge_id']} | {show(edge['subject'])} | {edge['relation']} | "
            f"{show(edge['object'])} | out={edge['out_degree']}, in={edge['in_degree']}"
        )
    lines += ["", "Image edges (edge ID | entity | has_image | image ID):"]
    for edge in record["image_edges"]:
        lines.append(
            f"- {edge['edge_id']} | {show(edge['subject'])} | has_image | {edge['image_id']}"
        )
    return "\n".join(lines)


def render_images(record: dict, dataset: Dataset) -> str:
    lines = ["The images are attached after this prompt, in this order:"]
    for position, edge in enumerate(record["image_edges"], start=1):
        lines.append(
            f"- Attached image {position} = {edge['image_id']} "
            f"(linked to {dataset.shown(record, edge['subject'])} by {edge['edge_id']})"
        )
    return "\n".join(lines)


def render_attributes(
    record: dict, attributes_by_entity: Dict[str, List[Tuple[str, str]]], dataset: Dataset
) -> str:
    lines = []
    for uri in entity_uris(record):
        for attribute, value in attributes_by_entity.get(uri, []):
            lines.append(f"- ({dataset.shown(record, uri)}, {uri_label(attribute)}, {value})")
    return "\n".join(lines) if lines else "- (none available for these entities)"


def build_prompt(
    record: dict, attributes_by_entity: Dict[str, List[Tuple[str, str]]], dataset: Dataset
) -> str:
    template = dataset.prompt_path.read_text(encoding="utf-8")
    # str.replace rather than str.format, so the JSON braces in the template need no escaping
    return (
        template.replace("{subgraph}", render_subgraph(record, dataset))
        .replace("{images}", render_images(record, dataset))
        .replace("{attributes}", render_attributes(record, attributes_by_entity, dataset))
    )


def qa_schema(record: dict) -> dict:
    """JSON schema covering both the OK and the INVALID_SUBGRAPH reply.

    Strict structured outputs need every property to be required, so the fields that only
    one of the two replies uses are nullable.
    """

    def nullable(schema: dict) -> dict:
        return {"anyOf": [schema, {"type": "null"}]}

    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["OK", INVALID_SENTINEL]},
            "reason": nullable({"type": "string"}),
            "question": nullable({"type": "string"}),
            "answer": nullable({"type": "string"}),
            "answer_node_id": nullable({"type": "string", "enum": entity_uris(record)}),
            "answer_type": nullable({"type": "string", "enum": ["entity", "attribute"]}),
            "chain": nullable({"type": "string"}),
            "num_hops": nullable({"type": "integer"}),
            "num_operations": nullable({"type": "integer"}),
            "visual_claims": nullable({"type": "array", "items": {"type": "string"}}),
        },
        "required": [
            "status", "reason", "question", "answer", "answer_node_id", "answer_type",
            "chain", "num_hops", "num_operations", "visual_claims",
        ],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

# one "-[<relation> (<edge ID>)]->" step of the chain; models write a hop traversed against
# the stored direction as "<-[<relation> (<edge ID>)]-", which is accepted too (check_chain
# works out the direction from the edge itself)
CHAIN_EDGE = re.compile(r"\s*<?-\[\s*(.+?)\s*\(\s*([^()\s]+)\s*\)\s*\]->?\s*")


def parse_chain(chain: str) -> Tuple[List[str], List[Tuple[str, str]], Optional[str]]:
    """Chain string -> (nodes, [(relation, edge id)], trailing attribute or None)."""
    parts = CHAIN_EDGE.split(chain.strip())
    nodes = parts[0::3]
    steps = list(zip(parts[1::3], parts[2::3]))
    attribute = None
    if " -> " in nodes[-1]:
        nodes[-1], attribute = (part.strip() for part in nodes[-1].split(" -> ", 1))
    return [node.strip() for node in nodes], steps, attribute


def check_chain(
    record: dict, reply: dict, attributes_by_entity: Dict[str, List[Tuple[str, str]]],
    issues: List[str], dataset: Dataset,
) -> Tuple[List[str], List[str]]:
    """Validate the reply's route; returns (supporting edge ids, image ids used)."""
    factual_by_id = {e["edge_id"]: e for e in record["factual_edges"]}
    image_edge_by_id = {e["edge_id"]: e for e in record["image_edges"]}
    nodes, steps, attribute = parse_chain(reply.get("chain") or "")
    if not steps:
        issues.append("chain has no edges")
        return [], []

    supporting_edge_ids, image_ids_used, hops = [], [], 0
    for position, (relation, edge_id) in enumerate(steps):
        source, target = nodes[position], nodes[position + 1]
        supporting_edge_ids.append(edge_id)
        if edge_id in image_edge_by_id:
            edge = image_edge_by_id[edge_id]
            image_ids_used.append(edge["image_id"])
            if position != 0:
                issues.append(f"image edge {edge_id} is not the first step of the chain")
            if source != edge["image_id"] or target != dataset.node(record, edge["subject"]):
                issues.append(f"image edge {edge_id} does not link {source} to {target}")
            continue
        if edge_id not in factual_by_id:
            issues.append(f"unknown edge id in chain: {edge_id}")
            continue
        hops += 1
        edge = factual_by_id[edge_id]
        head, tail = dataset.node(record, edge["subject"]), dataset.node(record, edge["object"])
        expected_relation = dataset.relation(edge["relation"])
        if relation != expected_relation:
            issues.append(f"{edge_id}: chain says {relation}, edge is {expected_relation}")
        if (source, target) == (head, tail):
            fan_out, side = edge["out_degree"], "out"
        elif (source, target) == (tail, head):
            fan_out, side = edge["in_degree"], "in"
        else:
            issues.append(f"{edge_id} does not connect {source} and {target}")
            continue
        if fan_out != 1:
            issues.append(f"hop {edge_id} ({source} -> {target}) has fan-out {side}={fan_out}")

    if not image_ids_used:
        issues.append("chain does not start with an image edge")
    if not 1 <= hops <= MAX_HOPS:
        issues.append(f"chain has {hops} hops, expected 1 to {MAX_HOPS}")
    if reply.get("num_hops") != hops:
        issues.append(f"num_hops={reply.get('num_hops')} but the chain has {hops} hops")
    expected_operations = 2 + hops + (1 if attribute else 0)
    if reply.get("num_operations") != expected_operations:
        issues.append(
            f"num_operations={reply.get('num_operations')}, expected {expected_operations}"
        )

    answer, target_uri = reply.get("answer") or "", reply.get("answer_node_id")
    if target_uri and dataset.node(record, target_uri) != nodes[-1]:
        issues.append(f"answer_node_id {target_uri} is not the last node of the chain")
    if reply.get("answer_type") == "entity":
        if attribute:
            issues.append("entity answer but the chain ends with an attribute")
        if target_uri and answer != dataset.node(record, target_uri):
            issues.append(f"answer {answer!r} is not the name of {target_uri}")
    elif reply.get("answer_type") == "attribute":
        values = [
            value for name, value in attributes_by_entity.get(target_uri or "", [])
            if uri_label(name) == attribute
        ]
        if not values:
            issues.append(f"{target_uri} has no attribute {attribute!r}")
        elif len(set(values)) > 1:
            issues.append(f"{attribute} has several values for {target_uri}: {values}")
        elif answer != values[0]:
            issues.append(f"answer {answer!r} differs from the attribute value {values[0]!r}")
    return supporting_edge_ids, image_ids_used


def build_qa_record(
    record: dict, reply: dict, attributes_by_entity: Dict[str, List[Tuple[str, str]]],
    model: str, dataset: Dataset,
) -> dict:
    issues: List[str] = []
    supporting_edge_ids, image_ids_used = check_chain(
        record, reply, attributes_by_entity, issues, dataset
    )
    supporting = set(supporting_edge_ids)
    return {
        "qa_id": f"{record['subgraph_id']}_qa",
        "subgraph_id": record["subgraph_id"],
        "question_mode": MODE,
        "question": reply.get("question") or "",
        "answer": reply.get("answer") or "",
        "answer_type": reply.get("answer_type"),
        "answer_node_id": reply.get("answer_node_id"),
        "chain": reply.get("chain"),
        "num_hops": reply.get("num_hops"),
        "num_operations": reply.get("num_operations"),
        "visual_claims": reply.get("visual_claims") or [],
        "supporting_edge_ids": supporting_edge_ids,
        "image_ids_used": image_ids_used,
        "supporting_subgraph": {
            "factual_edges": [e for e in record["factual_edges"] if e["edge_id"] in supporting],
            "image_edges": [e for e in record["image_edges"] if e["edge_id"] in supporting],
        },
        "validation_issues": issues,
        "generator": {"model": model},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_llm_arguments(parser)
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), default="db15k",
        help="sets the defaults of --subgraph-dir, --data-dir, --output-dir and the prompt",
    )
    parser.add_argument(
        "--subgraph-ids", nargs="+", help="only these subgraphs (default: all in the mode file)"
    )
    parser.add_argument("--start", type=int, default=0, help="index of the first subgraph")
    parser.add_argument("--limit", type=int, help="maximum number of subgraphs to process")
    parser.add_argument("--subgraph-dir", type=Path, help="default: set by --dataset")
    parser.add_argument("--data-dir", type=Path, help="default: set by --dataset")
    parser.add_argument("--output-dir", type=Path, help="default: set by --dataset")
    parser.add_argument("--max-image-side", type=int, default=1024)
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    args.subgraph_dir = args.subgraph_dir or dataset.subgraph_dir
    args.data_dir = args.data_dir or dataset.data_dir
    args.output_dir = args.output_dir or dataset.output_dir

    load_dotenv(REPO_ROOT / ".env")
    client = make_client(args)

    attributes_by_entity = load_attributes(dataset, args.data_dir)
    subgraphs = load_subgraphs(args.subgraph_dir / f"{MODE}.jsonl")
    if args.subgraph_ids:
        wanted = set(args.subgraph_ids)
        subgraphs = [s for s in subgraphs if s["subgraph_id"] in wanted]
        missing = wanted - {s["subgraph_id"] for s in subgraphs}
        if missing:
            sys.exit(f"Subgraph ids not found in {MODE}.jsonl: {sorted(missing)}")
    end = None if args.limit is None else args.start + args.limit
    subgraphs = subgraphs[args.start:end]

    model_dir = args.output_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / f"{MODE}.jsonl"
    errors_path = model_dir / f"{MODE}.errors.jsonl"
    invalid_path = model_dir / f"{MODE}.invalid.jsonl"
    done = completed_subgraph_ids(output_path) | completed_subgraph_ids(invalid_path)

    generated = skipped = failed = invalid = 0
    for position, record in enumerate(subgraphs, start=1):
        subgraph_id = record["subgraph_id"]
        if subgraph_id in done:
            skipped += 1
            continue
        print(f"[{position}/{len(subgraphs)}] {subgraph_id}", flush=True)

        prompt = build_prompt(record, attributes_by_entity, dataset)
        schema = qa_schema(record)
        images_b64 = [
            encode_image(REPO_ROOT / edge["image_path"], args.max_image_side)
            for edge in record["image_edges"]
        ]

        raw_reply = None
        try:
            raw_reply = generate(args, client, prompt, images_b64, schema)
            reply =parse_json_reply(raw_reply)
            if reply.get("status") == INVALID_SENTINEL:
                invalid += 1
                print(f"  rejected by the model: {reply.get('reason')}")
                append_jsonl(invalid_path, {
                    "subgraph_id": subgraph_id, "reason": reply.get("reason"),
                    "generator": {"model": args.model},
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "raw_reply": raw_reply,
                })
                continue
            qa_record = build_qa_record(
                record, reply, attributes_by_entity, args.model, dataset
            )
        except Exception as error:  # keep going; one bad subgraph should not stop the run
            failed += 1
            print(f"  failed: {error!r}", file=sys.stderr)
            append_jsonl(errors_path, {
                "subgraph_id": subgraph_id, "error": repr(error), "raw_reply": raw_reply,
            })
            continue

        append_jsonl(output_path, qa_record)
        generated += 1
        print(f"  Q: {qa_record['question']}\n  A: {qa_record['answer']} "
              f"(hops={qa_record['num_hops']}, issues={len(qa_record['validation_issues'])})")
        print(f"  chain: {qa_record['chain']}")
        for issue in qa_record["validation_issues"]:
            print(f"  issue: {issue}")

    print(f"Done: {generated} generated, {skipped} already present, {invalid} rejected as "
          f"{INVALID_SENTINEL}, {failed} failed -> {output_path}")


if __name__ == "__main__":
    main()
