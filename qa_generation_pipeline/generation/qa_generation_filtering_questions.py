"""Generate one filtering question per candidate-group subgraph with an LLM.

Follows qa_generation_point_questions.py, specialised to prompts/DB15K/filtering_questions_prompt.txt.
Subgraphs are read from qa_generation_outputs/DB15K/subgraphs/filtering_questions.jsonl (written by
db15k_filtering_subgraph_sampling.py) and processed one at a time:
  1. the subgraph is rendered as text and inserted into the prompt template (placeholders
     {subgraph}, {images}, {attributes}); every fact edge is written as
     "edge ID | head | relation | tail" (the point-question format without out/in), and
     {attributes} lists only the group's eligible attributes, one (entity, attribute, value)
     line per candidate;
  2. the prompt plus the source entity's image are sent to the model (gpt-*: OpenAI,
     claude-*: Anthropic, otherwise Ollama; see --model and --provider);
  3. the model chooses one eligible attribute and a condition (operator and value) and writes
     the question. It returns no answer: the gold answer is computed here, over the complete
     candidate set, with the same comparison the sampler uses (dates compared by year).
     The condition is checked (known eligible attribute, = only for years, a whole year for
     date/year attributes, at least one candidate satisfying it and one failing it, no
     candidate equal to a < / > value); failed checks are listed in validation_issues and the
     question is kept either way.

Results are appended to qa_generation_outputs/DB15K/generated_questions/<model>/filtering_questions.jsonl.
Failed generations go to filtering_questions.errors.jsonl and subgraphs the model rejects
(status INVALID_SUBGRAPH) go to filtering_questions.invalid.jsonl. Generated and rejected
subgraphs are skipped on later runs, failed ones are retried.

FB15K-237 (--dataset fb15k237): subgraphs, prompt and outputs default to
qa_generation_outputs/FB15K-237/subgraphs, prompts/FB15K-237/filtering_questions_prompt.txt and
qa_generation_outputs/FB15K-237/generated_questions. Entities are shown to the model by name (the record's entity_names),
relations exactly as stored in the graph, never shortened; dates are years (see
fb15k237_subgraph_sampling.py), and answers are written as entity names.

Examples:
  python qa_generation_pipeline/generation/qa_generation_filtering_questions.py --limit 3
  python qa_generation_pipeline/generation/qa_generation_filtering_questions.py --dataset fb15k237 --limit 3
  python qa_generation_pipeline/generation/qa_generation_filtering_questions.py \
      --subgraph-ids filtering_questions_00000
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

# the samplers live in ../sampling
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampling"))

from db15k_filtering_subgraph_sampling import MODE, day_of, satisfies
from qa_generation import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SUBGRAPH_DIR,
    INVALID_SENTINEL,
    PROMPTS_DIR,
    add_llm_arguments,
    append_jsonl,
    completed_subgraph_ids,
    encode_image,
    load_subgraphs,
    generate,
    make_client,
    parse_json_reply,
    uri_label,
)
from subgraph_sampling import REPO_ROOT



@dataclass(frozen=True)
class Dataset:
    """How a dataset's entities are shown to the model and written in answers."""

    name: str
    subgraph_dir: Path
    output_dir: Path
    prompt_path: Path

    @property
    def is_fb(self) -> bool:
        return self.name == "fb15k237"

    def shown(self, record: dict, uri: str) -> str:
        """Entity as written in the prompt: full ID (DB15K) or name (FB15K-237)."""
        return record["entity_names"][uri] if self.is_fb else uri

    def answer_name(self, record: dict, uri: str) -> str:
        return record["entity_names"][uri] if self.is_fb else uri_label(uri)


DATASETS: Dict[str, Dataset] = {
    "db15k": Dataset(
        "db15k", DEFAULT_SUBGRAPH_DIR, DEFAULT_OUTPUT_DIR,
        PROMPTS_DIR / "DB15K" / "filtering_questions_prompt.txt",
    ),
    "fb15k237": Dataset(
        "fb15k237", REPO_ROOT / "qa_generation_outputs" / "FB15K-237" / "subgraphs",
        REPO_ROOT / "qa_generation_outputs" / "FB15K-237" / "generated_questions",
        PROMPTS_DIR / "FB15K-237" / "filtering_questions_prompt.txt",
    ),
}
OPERATORS = ["<", ">", "="]
YEAR_KINDS = ("date", "year")  # compared by year, so the value must be a whole year
KIND_NOTES = {  # shown next to each attribute in the prompt
    "date": "date; <, > by year; = by year or by exact day",
    "year": "year; <, > or =",
    "number": "number; <, > or =",
    "code": "code, compared as text; = only",
}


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
    format the prompt describes. Relations are always written in full."""
    show = lambda uri: dataset.shown(record, uri)  # noqa: E731
    lines = ["Entities:"]
    if dataset.is_fb:
        lines += [f"- {show(uri)} (ID: {uri})" for uri in entity_uris(record)]
    else:
        lines += [f"- {uri}" for uri in entity_uris(record)]
    lines += ["", "Fact edges (edge ID | head | relation | tail):"]
    for edge in record["factual_edges"]:
        lines.append(
            f"- {edge['edge_id']} | {show(edge['subject'])} | {edge['relation']} | "
            f"{show(edge['object'])}"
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


def render_attributes(record: dict, dataset: Dataset) -> str:
    """Only the eligible attributes: a header with the attribute's kind, then one
    (entity, attribute, value) line per candidate."""
    lines = []
    for entry in record["filter"]["eligible_attributes"]:
        lines.append(f"{uri_label(entry['attribute'])} [{KIND_NOTES[entry['value_kind']]}]:")
        for candidate, value in entry["candidate_values"].items():
            lines.append(
                f"- ({dataset.shown(record, candidate)}, {uri_label(entry['attribute'])}, "
                f"{value['value']})"
            )
    return "\n".join(lines)


def build_prompt(record: dict, dataset: Dataset) -> str:
    template = dataset.prompt_path.read_text(encoding="utf-8")
    # str.replace rather than str.format, so the JSON braces in the template need no escaping
    return (
        template.replace("{subgraph}", render_subgraph(record, dataset))
        .replace("{images}", render_images(record, dataset))
        .replace("{attributes}", render_attributes(record, dataset))
    )


def eligible_by_name(record: dict) -> Dict[str, dict]:
    """Attribute short name (as shown in the prompt) -> eligible attribute entry."""
    return {uri_label(e["attribute"]): e for e in record["filter"]["eligible_attributes"]}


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
            "attribute": nullable({"type": "string", "enum": sorted(eligible_by_name(record))}),
            "operator": nullable({"type": "string", "enum": OPERATORS}),
            "value": nullable({"anyOf": [{"type": "number"}, {"type": "string"}]}),
            "visual_claims": nullable({"type": "array", "items": {"type": "string"}}),
        },
        "required": [
            "status", "reason", "question", "attribute", "operator", "value", "visual_claims",
        ],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def normalise_value(value) -> Optional[float]:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def check_condition(
    record: dict, reply: dict, issues: List[str]
) -> Tuple[Optional[dict], Dict[str, dict]]:
    """Validates the chosen condition; returns (condition, per-candidate values with the
    gold decision). The gold answer is computed even if a check fails."""
    entry = eligible_by_name(record).get(reply.get("attribute") or "")
    operator, value = reply.get("operator"), normalise_value(reply.get("value"))
    if entry is None:
        issues.append(f"attribute {reply.get('attribute')!r} is not an eligible attribute")
        return None, {}
    if operator not in OPERATORS or value is None:
        issues.append(f"condition is incomplete: operator={operator!r}, value={value!r}")
        return None, {}

    kind = entry["value_kind"]
    granularity = "year" if kind in YEAR_KINDS else "value"
    if kind == "code":
        value = str(value)  # codes are compared as the stored text
    elif kind == "date" and operator == "=" and isinstance(value, str):
        day = day_of(value)  # exact-day condition, e.g. "1962-03-12"
        if day is None:
            issues.append(f"{reply['attribute']}: {value!r} is neither a year nor a YYYY-MM-DD date")
            return None, {}
        value, granularity = day, "day"
    elif isinstance(value, str):
        issues.append(f"{reply['attribute']} is a {kind}, but the value is the text {value!r}")
        return None, {}
    if operator in ("<", ">") and kind == "code":
        issues.append(f"{reply['attribute']} is a code, so only '=' is allowed")
    if kind in YEAR_KINDS and granularity == "year" and not isinstance(value, int):
        issues.append(f"{reply['attribute']} is compared by year, but the value is {value!r}")

    condition = {
        "attribute": entry["attribute"], "operator": operator, "value": value,
        "value_kind": kind, "granularity": granularity,
    }
    candidate_values = {}
    for candidate, stored in entry["candidate_values"].items():
        candidate_values[candidate] = {
            "value": stored["value"],
            "comparison_value": stored["comparison_value"],
            "satisfies": satisfies(stored["comparison_value"], condition, stored.get("day_value")),
        }

    qualifying = sum(v["satisfies"] for v in candidate_values.values())
    if qualifying == 0:
        issues.append("no candidate satisfies the condition")
    elif qualifying == len(candidate_values):
        issues.append("every candidate satisfies the condition, so nothing is filtered")
    if operator in ("<", ">") and any(
        v["comparison_value"] == value for v in candidate_values.values()
    ):
        issues.append(f"the value {value} equals a candidate's value")
    return condition, candidate_values


def output_condition(condition: Optional[dict]) -> Optional[dict]:
    """The condition as stored: granularity is internal (an exact-day date condition is the one
    whose value is a "YYYY-MM-DD" string)."""
    if condition is None:
        return None
    return {k: v for k, v in condition.items() if k != "granularity"}


def build_qa_record(
    record: dict, reply: dict, model: str, dataset: Dataset,
) -> dict:
    issues: List[str] = []
    condition, candidate_values = check_condition(record, reply, issues)
    gold = [c for c in record["filter"]["candidates"] if candidate_values.get(c, {}).get("satisfies")]
    return {
        "qa_id": f"{record['subgraph_id']}_qa",
        "subgraph_id": record["subgraph_id"],
        "question_mode": MODE,
        "question": reply.get("question") or "",
        "answer": [dataset.answer_name(record, c) for c in gold],
        "answer_node_ids": gold,
        "source_entity": record["seed_entity"],
        "relation": record["filter"]["relation"],
        "condition": output_condition(condition),
        "candidates": record["filter"]["candidates"],
        "candidate_values": candidate_values,
        "visual_claims": reply.get("visual_claims") or [],
        "supporting_edge_ids": [e["edge_id"] for e in record["image_edges"] + record["factual_edges"]],
        "image_ids_used": [e["image_id"] for e in record["image_edges"]],
        "supporting_subgraph": {
            "factual_edges": record["factual_edges"],
            "image_edges": record["image_edges"],
        },
        "validation_issues": issues,
        "generator": {"model": model},
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_llm_arguments(parser)
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), default="db15k",
        help="sets the defaults of --subgraph-dir, --output-dir and the prompt",
    )
    parser.add_argument(
        "--subgraph-ids", nargs="+", help="only these subgraphs (default: all in the mode file)"
    )
    parser.add_argument("--start", type=int, default=0, help="index of the first subgraph")
    parser.add_argument("--limit", type=int, help="maximum number of subgraphs to process")
    parser.add_argument("--subgraph-dir", type=Path, help="default: set by --dataset")
    parser.add_argument("--output-dir", type=Path, help="default: set by --dataset")
    parser.add_argument("--max-image-side", type=int, default=1024)
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    args.subgraph_dir = args.subgraph_dir or dataset.subgraph_dir
    args.output_dir = args.output_dir or dataset.output_dir

    load_dotenv(REPO_ROOT / ".env")
    client = make_client(args)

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

        prompt = build_prompt(record, dataset)
        schema = qa_schema(record)
        images_b64 = [
            encode_image(REPO_ROOT / edge["image_path"], args.max_image_side)
            for edge in record["image_edges"]
        ]

        raw_reply = None
        started = time.monotonic()
        try:
            raw_reply = generate(args, client, prompt, images_b64, schema)
            seconds = time.monotonic() - started
            reply = parse_json_reply(raw_reply)
            if reply.get("status") == INVALID_SENTINEL:
                invalid += 1
                print(f"  rejected by the model: {reply.get('reason')}")
                append_jsonl(invalid_path, {
                    "subgraph_id": subgraph_id, "reason": reply.get("reason"),
                    "generator": {"model": args.model},
                    "generation_time_seconds": round(seconds, 3), "raw_reply": raw_reply,
                })
                continue
            qa_record = build_qa_record(
                record, reply, args.model, dataset
            )
        except Exception as error:  # keep going; one bad subgraph should not stop the run
            failed += 1
            print(f"  failed: {error!r}", file=sys.stderr)
            append_jsonl(errors_path, {
                "subgraph_id": subgraph_id, "error": repr(error), "raw_reply": raw_reply,
                "generation_time_seconds": round(time.monotonic() - started, 3),
            })
            continue

        append_jsonl(output_path, qa_record)
        generated += 1
        condition = qa_record["condition"] or {}
        print(f"  Q: {qa_record['question']}\n  A: {qa_record['answer']} "
              f"({uri_label(condition.get('attribute', ''))} {condition.get('operator')} "
              f"{condition.get('value')}; {len(qa_record['answer'])}/"
              f"{len(qa_record['candidates'])} qualify; "
              f"issues={len(qa_record['validation_issues'])})")
        for issue in qa_record["validation_issues"]:
            print(f"  issue: {issue}")

    print(f"Done: {generated} generated, {skipped} already present, {invalid} rejected as "
          f"{INVALID_SENTINEL}, {failed} failed -> {output_path}")


if __name__ == "__main__":
    main()
