"""Generate one multimodal QA pair per sampled subgraph with an LLM.

For a chosen question mode, reads subgraphs from qa_generation_outputs/DB15K/subgraphs/<mode>.jsonl (written by
subgraph_sampling.py) and processes them one at a time:
  1. the subgraph's facts and has_image edges are rendered as text and inserted into the
     mode's prompt template (prompts/<mode>.txt, placeholders {subgraph}, {images},
     {attributes}, {output_format}); {attributes} lists the numeric attributes that
     DB15K_NumericalTriples.txt holds for the subgraph's entities;
  2. the prompt plus the subgraph's images (attached in the order they are listed in the
     prompt) are sent to a local Ollama model, an OpenAI model or a Claude model; the
     provider follows from the model name (gpt-* -> OpenAI, claude-* -> Anthropic,
     anything else -> Ollama) unless --provider is given;
  3. the returned JSON is validated against the subgraph, the supporting subgraph is
     resolved from the supporting edge ids, and the reasoning-hop count is computed.

Results are appended to qa_generation_outputs/DB15K/generated_questions/<model>/<mode>.jsonl; subgraphs already present there
are skipped. Failed generations go to qa_generation_outputs/DB15K/generated_questions/<model>/<mode>.errors.jsonl, and
subgraphs the model rejects with the INVALID_SUBGRAPH sentinel go to
qa_generation_outputs/DB15K/generated_questions/<model>/<mode>.invalid.jsonl; both rejected and generated subgraphs are skipped
on later runs, failed ones are retried.

Reasoning-hop count: the eccentricity of the answer node inside the supporting subgraph,
i.e. the largest shortest-path distance (undirected, image nodes included) from the answer
node to any other node of the supporting subgraph. With several answer nodes, the maximum
is taken. It is null (and flagged in validation_issues) when an answer node is not part of
the supporting subgraph or the supporting subgraph is not connected.

Examples:
  python qa_generation_pipeline/generation/qa_generation.py --mode point_questions \
      --model gemma4:12b --limit 5
  python qa_generation_pipeline/generation/qa_generation.py --mode point_questions \
      --model claude-opus-5-5 --effort medium --limit 5
  python qa_generation_pipeline/generation/qa_generation.py --mode text_to_vision \
      --model gpt-5.6-sol --subgraph-ids text_to_vision_00000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import unquote

import requests
from dotenv import load_dotenv
from PIL import Image

# the samplers live in ../sampling
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampling"))

from db15k_point_subgraph_sampling import MODE as POINT_QUESTIONS_MODE  # noqa: E402
from subgraph_sampling import (  # noqa: E402
    DEFAULT_DATA_DIR,
    MODE_CONFIGS,
    REPO_ROOT,
    shortest_path_lengths,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
MODES = sorted([*MODE_CONFIGS, POINT_QUESTIONS_MODE])
# prompt templates not named after their mode (the default is prompts/<mode with dashes>.txt)
PROMPT_FILES = {POINT_QUESTIONS_MODE: "point_questions_prompt.txt"}
DEFAULT_SUBGRAPH_DIR = REPO_ROOT / "qa_generation_outputs" / "DB15K" / "subgraphs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "qa_generation_outputs" / "DB15K" / "generated_questions"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
# what the prompts tell the model to return when no valid pair can be built
INVALID_SENTINEL = "INVALID_SUBGRAPH"

PROVIDERS = ["ollama", "openai", "anthropic"]
# Claude settings: thinking is left to the model (adaptive) and steered with the effort level
ANTHROPIC_EFFORTS = ["low", "medium", "high", "xhigh", "max"]
ANTHROPIC_DEFAULT_EFFORT = "high"
ANTHROPIC_MAX_TOKENS = 64000
# models that accept the server-side fallback, which re-runs a refused request on another model
ANTHROPIC_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
# OpenAI settings: reasoning effort is left to the model; the output cap (reasoning included)
# stops a runaway reply, which would otherwise reason up to the model's limit and be billed
OPENAI_MAX_OUTPUT_TOKENS = 8000
# long enough for a reply that hits the cap to come back, so its usage is logged; a request
# the client gives up on is still billed by OpenAI but its usage is never returned
OPENAI_TIMEOUT = 600
ANTHROPIC_TIMEOUT = 120


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def uri_label(uri: str) -> str:
    """Readable local name of a URI, e.g. .../resource/New_York_City -> New_York_City."""
    return unquote(re.split(r"[/#]", uri.rstrip("/"))[-1])


def entity_ids_for(record: dict) -> Dict[str, str]:
    """Entity URI -> node id shown to the LLM (the local name, or the full URI on a clash)."""
    uris = set()
    for edge in record["factual_edges"]:
        uris.update((edge["subject"], edge["object"]))
    for edge in record["image_edges"]:
        uris.add(edge["subject"])
    label_counts: Dict[str, int] = {}
    for uri in uris:
        label_counts[uri_label(uri)] = label_counts.get(uri_label(uri), 0) + 1
    return {
        uri: uri_label(uri) if label_counts[uri_label(uri)] == 1 else uri for uri in sorted(uris)
    }


def render_subgraph(record: dict, entity_ids: Dict[str, str]) -> str:
    lines = ["Entities:"]
    lines += [f"- {node_id}" for node_id in sorted(entity_ids.values())]
    lines += ["", "Facts (edge_id: subject --relation--> object):"]
    for edge in record["factual_edges"]:
        lines.append(
            f"- {edge['edge_id']}: {entity_ids[edge['subject']]} "
            f"--{uri_label(edge['relation'])}--> {entity_ids[edge['object']]}"
        )
    lines += ["", "Image edges (edge_id: entity --has_image--> image_id):"]
    for edge in record["image_edges"]:
        lines.append(
            f"- {edge['edge_id']}: {entity_ids[edge['subject']]} --has_image--> {edge['image_id']}"
        )
    return "\n".join(lines)


def load_numerical_attributes(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, List[Tuple[str, str]]]:
    """entity URI -> [(attribute URI, literal value)] from DB15K_NumericalTriples.txt.

    These literals are not graph nodes (subgraph_sampling.py leaves them out of the traversable
    graph); they are only shown alongside a subgraph as attributes of its entities.
    """
    # "<s> <p> "value"^^<type> ." and, for 36 malformed date lines, a bare "<s> <p> value"
    quoted_literal = re.compile(r'^<([^>]+)>\s+<([^>]+)>\s+"([^"]*)"(?:\^\^<[^>]+>)?\s+\.$')
    bare_literal = re.compile(r"^<([^>]+)>\s+<([^>]+)>\s+(\S+)\s*\.?$")

    attributes: Dict[str, List[Tuple[str, str]]] = {}
    with open(data_dir / "DB15K_NumericalTriples.txt", encoding="utf-8") as triples_file:
        for line_number, line in enumerate(triples_file, start=1):
            line = line.strip()
            if not line:
                continue
            match = quoted_literal.match(line) or bare_literal.match(line)
            if not match:
                raise ValueError(f"Malformed numerical triple on line {line_number}: {line!r}")
            entity, attribute, value = match.groups()
            attributes.setdefault(entity, []).append((attribute, value))
    return attributes


def render_attributes(
    entity_ids: Dict[str, str], attributes_by_entity: Dict[str, List[Tuple[str, str]]]
) -> str:
    """Numeric attributes of the subgraph's entities, as (entity, attribute, value) tuples."""
    lines = []
    for uri in sorted(entity_ids, key=lambda uri: entity_ids[uri]):
        for attribute, value in attributes_by_entity.get(uri, []):
            lines.append(f"- ({entity_ids[uri]}, {uri_label(attribute)}, {value})")
    return "\n".join(lines) if lines else "- (none available for these entities)"


def render_images(record: dict, entity_ids: Dict[str, str]) -> str:
    lines = ["The images are attached after this prompt, in this order:"]
    for position, edge in enumerate(record["image_edges"], start=1):
        lines.append(
            f"- Attached image {position} = {edge['image_id']} "
            f"(depicts {entity_ids[edge['subject']]})"
        )
    return "\n".join(lines)


def build_prompt(
    record: dict,
    mode: str,
    entity_ids: Dict[str, str],
    attributes_by_entity: Dict[str, List[Tuple[str, str]]],
) -> str:
    prompt_file = PROMPT_FILES.get(mode, f"{mode.replace('_', '-')}.txt")
    template = (PROMPTS_DIR / "DB15K" / prompt_file).read_text(encoding="utf-8")
    if "{output_format}" in template:
        output_format = (PROMPTS_DIR / "DB15K" / "output-format.txt").read_text(encoding="utf-8")
        template = template.replace("{output_format}", output_format.strip())
    # str.replace rather than str.format, so braces in the templates need no escaping
    return (
        template.replace("{subgraph}", render_subgraph(record, entity_ids))
        .replace("{images}", render_images(record, entity_ids))
        .replace("{attributes}", render_attributes(entity_ids, attributes_by_entity))
    )


def encode_image(path: Path, max_side: int) -> str:
    """Base64 JPEG of the image, downscaled so its longest side is at most max_side."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def qa_schema(record: dict, entity_ids: Dict[str, str]) -> dict:
    """JSON schema for the reply; ids are restricted to those present in the subgraph."""
    edge_ids = [e["edge_id"] for e in record["factual_edges"] + record["image_edges"]]
    image_ids = [e["image_id"] for e in record["image_edges"]]
    node_ids = sorted(set(entity_ids.values())) + image_ids

    def id_list(ids: List[str]) -> dict:
        return {"type": "array", "items": {"type": "string", "enum": ids}}

    return {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "answer_node_ids": id_list(node_ids),
            "supporting_edge_ids": id_list(edge_ids),
            "image_ids_used": id_list(image_ids),
        },
        "required": [
            "question", "answer", "answer_node_ids", "supporting_edge_ids", "image_ids_used",
        ],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------


def call_ollama(
    model: str, prompt: str, images_b64: List[str], schema: dict,
    temperature: Optional[float], host: str, num_ctx: int, think: Optional[bool],
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": images_b64}],
        "format": schema,
        "stream": False,
        "options": {"num_ctx": num_ctx},
    }
    if temperature is not None:
        payload["options"]["temperature"] = temperature
    if think is not None:
        payload["think"] = think
    response = requests.post(f"{host.rstrip('/')}/api/chat", json=payload, timeout=1800)
    if not response.ok:
        raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
    body = response.json()
    if not body["message"]["content"].strip():
        raise RuntimeError(
            f"Ollama returned no content (done_reason={body.get('done_reason')!r}); "
            "try a larger --num-ctx, or run without --think"
        )
    return body["message"]["content"]


def call_openai(
    client, model: str, prompt: str, images_b64: List[str], schema: dict,
    temperature: Optional[float], max_output_tokens: int,
) -> str:
    content = [{"type": "input_text", "text": prompt}]
    content += [
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image_b64}"}
        for image_b64 in images_b64
    ]
    kwargs = {}
    if temperature is not None:  # reasoning models reject this parameter, so only send it if set
        kwargs["temperature"] = temperature
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": content}],
        text={"format": {"type": "json_schema", "name": "qa_pair", "schema": schema, "strict": True}},
        max_output_tokens=max_output_tokens,
        **kwargs,
    )
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None)
        raise RuntimeError(
            f"OpenAI reply incomplete ({reason}) after {response.usage.output_tokens} output "
            f"tokens; max_output_tokens={max_output_tokens}"
        )
    return response.output_text


def call_anthropic(
    client, model: str, prompt: str, images_b64: List[str], schema: dict,
    effort: str, max_tokens: int,
) -> str:
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}}
        for image_b64 in images_b64
    ]
    content.append({"type": "text", "text": prompt})
    # sent as extra_body because the installed SDK predates output_config and fallbacks
    body = {"output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    headers = {}
    if model in ANTHROPIC_FALLBACK_MODELS:
        body["fallbacks"] = "default"
        headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
    # streamed so that a large max_tokens does not hit the SDK's request timeout
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content}],
        extra_body=body,
        extra_headers=headers,
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":
        raise RuntimeError(f"Claude refused: {getattr(message, 'stop_details', None)}")
    if message.stop_reason == "max_tokens":
        raise RuntimeError(f"Claude hit max_tokens={max_tokens}; try a larger --max-tokens")
    return "".join(block.text for block in message.content if block.type == "text")


def infer_provider(model: str) -> str:
    if model.startswith("gpt-"):
        return "openai"
    if model.startswith("claude-"):
        return "anthropic"
    return "ollama"


def add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    """Model and provider options shared by the generation scripts."""
    parser.add_argument(
        "--model", required=True, help="e.g. gemma4:12b, gpt-5.6-sol or claude-opus-5-5"
    )
    parser.add_argument(
        "--provider", choices=PROVIDERS,
        help="default: openai for gpt-* models, anthropic for claude-* models, ollama otherwise",
    )
    parser.add_argument(
        "--temperature", type=float,
        help="omitted from the request if unset; not supported for Claude models",
    )
    parser.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST))
    parser.add_argument("--num-ctx", type=int, default=70000, help="Ollama context window") # default=16384
    parser.add_argument(
        "--think", action=argparse.BooleanOptionalAction, default=True,
        help="Ollama thinking; turning it off avoids gemma4 thinking until the context is full",
    )
    parser.add_argument(
        "--effort", choices=ANTHROPIC_EFFORTS, default=ANTHROPIC_DEFAULT_EFFORT,
        help="Claude effort level (how much the model thinks)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=ANTHROPIC_MAX_TOKENS,
        help="Claude output token limit, thinking included",
    )
    parser.add_argument(
        "--max-output-tokens", type=int, default=OPENAI_MAX_OUTPUT_TOKENS,
        help="OpenAI output token limit, reasoning included",
    )
    parser.add_argument(
        "--timeout", type=float,
        help="seconds to wait for an OpenAI / Claude reply before giving up on the subgraph "
             "(it is logged as failed and retried on the next run); for Claude it is the "
             f"longest gap between streamed chunks (default: {OPENAI_TIMEOUT} for OpenAI, "
             f"{ANTHROPIC_TIMEOUT} for Claude)",
    )


def make_client(args: argparse.Namespace):
    """Resolves args.provider if it was not given and returns the API client (None for Ollama)."""
    args.provider = args.provider or infer_provider(args.model)
    if args.provider == "ollama":
        return None
    key_name = {
        "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
    }[args.provider]
    if not os.environ.get(key_name):
        sys.exit(f"{key_name} is not set; add it to {REPO_ROOT / '.env'}")
    if args.provider == "openai":
        from openai import OpenAI

        # no SDK retries: they would retry a timed-out request and multiply the wait (and cost)
        return OpenAI(timeout=args.timeout or OPENAI_TIMEOUT, max_retries=0)
    if args.temperature is not None:
        sys.exit("--temperature is not supported for Claude models; use --effort instead")
    from anthropic import Anthropic

    return Anthropic(timeout=args.timeout or ANTHROPIC_TIMEOUT, max_retries=0)


def generate(
    args: argparse.Namespace, client, prompt: str, images_b64: List[str], schema: dict
) -> str:
    """Sends the prompt and images to the provider chosen by make_client; returns the reply text."""
    if args.provider == "ollama":
        return call_ollama(
            args.model, prompt, images_b64, schema, args.temperature, args.ollama_host,
            args.num_ctx, args.think,
        )
    if args.provider == "openai":
        return call_openai(
            client, args.model, prompt, images_b64, schema, args.temperature,
            args.max_output_tokens,
        )
    return call_anthropic(
        client, args.model, prompt, images_b64, schema, args.effort, args.max_tokens
    )


def parse_json_reply(text: str) -> dict:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def reasoning_hop_count(
    factual_edges: List[dict], image_edges: List[dict], answer_nodes: List[str]
) -> Optional[int]:
    adjacency: Dict[str, Set[str]] = {}

    def link(node_a: str, node_b: str) -> None:
        adjacency.setdefault(node_a, set()).add(node_b)
        adjacency.setdefault(node_b, set()).add(node_a)

    for edge in factual_edges:
        link(edge["subject"], edge["object"])
    for edge in image_edges:
        link(edge["subject"], edge["image_id"])

    if not answer_nodes or any(node not in adjacency for node in answer_nodes):
        return None
    eccentricities = []
    for node in answer_nodes:
        distances = shortest_path_lengths(adjacency, node)
        if len(distances) < len(adjacency):  # disconnected: some supporting node is unreachable
            return None
        eccentricities.append(max(distances.values()))
    return max(eccentricities)


def build_qa_record(
    record: dict, mode: str, reply: dict, entity_ids: Dict[str, str], model: str,
) -> dict:
    """Validate the LLM reply against the subgraph and assemble the output record."""
    issues: List[str] = []
    factual_by_id = {e["edge_id"]: e for e in record["factual_edges"]}
    image_edge_by_id = {e["edge_id"]: e for e in record["image_edges"]}
    image_edge_by_image = {e["image_id"]: e for e in record["image_edges"]}
    uri_by_node_id = {node_id: uri for uri, node_id in entity_ids.items()}

    image_ids_used = []
    for image_id in dict.fromkeys(reply.get("image_ids_used", [])):
        if image_id in image_edge_by_image:
            image_ids_used.append(image_id)
        else:
            issues.append(f"unknown image id dropped: {image_id}")

    supporting_edge_ids = []
    for edge_id in dict.fromkeys(reply.get("supporting_edge_ids", [])):
        if edge_id in factual_by_id or edge_id in image_edge_by_id:
            supporting_edge_ids.append(edge_id)
        else:
            issues.append(f"unknown edge id dropped: {edge_id}")
    # a used image is only reachable through its has_image edge, so that edge is required too
    for image_id in image_ids_used:
        edge_id = image_edge_by_image[image_id]["edge_id"]
        if edge_id not in supporting_edge_ids:
            supporting_edge_ids.append(edge_id)
            issues.append(f"has_image edge {edge_id} added for used image {image_id}")

    answer_nodes = []
    for node_id in dict.fromkeys(reply.get("answer_node_ids", [])):
        if node_id in uri_by_node_id:
            answer_nodes.append(uri_by_node_id[node_id])
        elif node_id in image_edge_by_image:
            answer_nodes.append(node_id)
        else:
            issues.append(f"unknown answer node dropped: {node_id}")

    supporting_factual = [factual_by_id[e] for e in supporting_edge_ids if e in factual_by_id]
    supporting_images = [image_edge_by_id[e] for e in supporting_edge_ids if e in image_edge_by_id]
    hop_count = reasoning_hop_count(supporting_factual, supporting_images, answer_nodes)
    if hop_count is None:
        issues.append(
            "hop count not computed: answer node missing from, or not connected to, "
            "the whole supporting subgraph"
        )

    return {
        "qa_id": f"{record['subgraph_id']}_qa",
        "subgraph_id": record["subgraph_id"],
        "question_mode": mode,
        "question": reply.get("question", ""),
        "answer": reply.get("answer", ""),
        "answer_node_ids": answer_nodes,
        "supporting_edge_ids": supporting_edge_ids,
        "image_ids_used": image_ids_used,
        "supporting_subgraph": {
            "factual_edges": supporting_factual,
            "image_edges": supporting_images,
        },
        "reasoning_hop_count": hop_count,
        "validation_issues": issues,
        "generator": {"model": model},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def load_subgraphs(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as subgraph_file:
        return [json.loads(line) for line in subgraph_file if line.strip()]


def completed_subgraph_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as qa_file:
        return {json.loads(line)["subgraph_id"] for line in qa_file if line.strip()}


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=MODES)
    add_llm_arguments(parser)
    parser.add_argument(
        "--subgraph-ids", nargs="+", help="only these subgraphs (default: all in the mode file)"
    )
    parser.add_argument("--start", type=int, default=0, help="index of the first subgraph")
    parser.add_argument("--limit", type=int, help="maximum number of subgraphs to process")
    parser.add_argument("--subgraph-dir", type=Path, default=DEFAULT_SUBGRAPH_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-image-side", type=int, default=1024)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    client = make_client(args)

    attributes_by_entity = load_numerical_attributes(args.data_dir)
    subgraphs = load_subgraphs(args.subgraph_dir / f"{args.mode}.jsonl")
    if args.subgraph_ids:
        wanted = set(args.subgraph_ids)
        subgraphs = [s for s in subgraphs if s["subgraph_id"] in wanted]
        missing = wanted - {s["subgraph_id"] for s in subgraphs}
        if missing:
            sys.exit(f"Subgraph ids not found in {args.mode}.jsonl: {sorted(missing)}")
    end = None if args.limit is None else args.start + args.limit
    subgraphs = subgraphs[args.start:end]

    model_dir = args.output_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / f"{args.mode}.jsonl"
    errors_path = model_dir / f"{args.mode}.errors.jsonl"
    invalid_path = model_dir / f"{args.mode}.invalid.jsonl"
    done = completed_subgraph_ids(output_path) | completed_subgraph_ids(invalid_path)

    generated = skipped = failed = invalid = 0
    for position, record in enumerate(subgraphs, start=1):
        subgraph_id = record["subgraph_id"]
        if subgraph_id in done:
            skipped += 1
            continue
        print(f"[{position}/{len(subgraphs)}] {subgraph_id}", flush=True)

        entity_ids = entity_ids_for(record)
        prompt = build_prompt(record, args.mode, entity_ids, attributes_by_entity)
        schema = qa_schema(record, entity_ids)
        images_b64 = [
            encode_image(REPO_ROOT / edge["image_path"], args.max_image_side)
            for edge in record["image_edges"]
        ]

        raw_reply = None
        try:
            raw_reply = generate(args, client, prompt, images_b64, schema)
            qa_record = build_qa_record(
                record, args.mode, parse_json_reply(raw_reply), entity_ids,
                args.model,
            )
        except Exception as error:  # keep going; one bad subgraph should not stop the run
            failed += 1
            print(f"  failed: {error!r}", file=sys.stderr)
            append_jsonl(errors_path, {
                "subgraph_id": subgraph_id, "error": repr(error), "raw_reply": raw_reply,
            })
            continue

        if qa_record["question"].strip() == INVALID_SENTINEL:
            invalid += 1
            print("  rejected by the model: INVALID_SUBGRAPH")
            append_jsonl(invalid_path, {
                "subgraph_id": subgraph_id, "generator": qa_record["generator"],
                "created_at": qa_record["created_at"], "raw_reply": raw_reply,
            })
            continue
        append_jsonl(output_path, qa_record)
        generated += 1
        print(f"  Q: {qa_record['question']}\n  A: {qa_record['answer']} "
              f"(hops={qa_record['reasoning_hop_count']})")

    print(f"Done: {generated} generated, {skipped} already present, {invalid} rejected as "
          f"INVALID_SUBGRAPH, {failed} failed -> {output_path}")


if __name__ == "__main__":
    main()
