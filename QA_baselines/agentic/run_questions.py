#!/usr/bin/env python3
"""Shared code for the agentic runners, plus a runner for Claude Code sessions.

run_questions_codex.py and run_questions_vibe.py, which produced the reported results, import
the prompt, options, result files and resume logic from here. Run directly, this script answers
each question in its own fresh, offline Claude Code session (not part of the reported results).

Usage (from the repository root):
    python3 QA_baselines/agentic/run_questions.py DB15K point_questions --limit 2

Repository layout used by all agentic runners:
    source_knowledge_graphs/<graph>/                         the graph (triples files + images/)
    qa_generation_outputs/<graph>/generated_questions/gpt-6.1-sol/<set>.jsonl   the questions
    results/<graph>/<set>/agentic_system/<model>/            the default --out
(<graph> is DB15K or FB15K-237; the results folder writes FB15K-237 as FB15K_237.)

Sessions use your logged-in Claude account, run offline in Claude Code's sandbox, and can
read only source_knowledge_graphs/<graph>/ (nothing else in the repo, so not the questions'
gold answers or other runs' results; see session_settings).

For each question, <out>/<NNN>/ gets:
    question.txt      the question
    prompt.txt        the exact prompt sent
    transcript.jsonl  raw stream-json events from Claude Code (the full runner trace)
    trace.json        ordered tool calls: tool, input, result, is_error (+ final answer)
    trace.md          the same, human-readable
    answer.json       the parsed final JSON answer (or raw text if it didn't parse)
    result.json       status, session id, cost, turns, duration, tool counts
<out>/summary.jsonl has one line per question. Re-running skips questions already done.
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DATA_ROOT = REPO_ROOT / "source_knowledge_graphs"
QUESTIONS_MODEL = "gpt-6.1-sol"  # generated_questions/<model>/ that holds the benchmark questions
QUESTION_SETS = {"point": "point_questions", "point_questions": "point_questions",
                 "filtering": "filtering_questions", "filtering_questions": "filtering_questions"}
GRAPHS = {
    # session_data: where Codex and Vibe sessions see the data, relative to their scratch
    # workspace. These are the paths of the original runs, so the prompts stay identical.
    "DB15K": {"session_data": "data/DB15K", "results": "DB15K"},
    "FB15K-237": {"session_data": "graphs/FB15K-237/data", "results": "FB15K_237"},
}
# Left in the graph folder by download_images.py; not part of the graph, so sessions never see them.
NON_GRAPH_FILES = {"manifest.tsv", "download_log.tsv"}

PROMPT_TEMPLATE = (
    "Answer the question using only the local knowledge graph in @{data}. "
    "Return JSON with an answers array. If you can't determine the answer, "
    'return {{"answers": [], "status": "unknown"}}.\n\nQuestion: {question}'
)


def system_append(args):
    """Session instructions; `data` is the graph's data folder relative to the session cwd."""
    data = args.session_data
    return (
        "You are running unattended in an offline batch. You have no internet access: do not try "
        f"to reach any network resource. Use only the files under {data}. Nobody can "
        "answer follow-up questions. Do not modify any files. Your final message must be only the "
        "JSON object, with no surrounding prose or code fences."
    )

TOOLS = "Read,Grep,Glob,Bash"
# Belt and braces: WebFetch/WebSearch are already absent because --tools excludes them,
# and the Bash sandbox below blocks all network access anyway.
DISALLOWED = [
    "WebFetch", "WebSearch",
    "Bash(curl:*)", "Bash(wget:*)", "Bash(nc:*)", "Bash(ssh:*)", "Bash(scp:*)",
    "Bash(git:*)", "Bash(pip:*)", "Bash(pip3:*)", "Bash(npm:*)", "Bash(brew:*)",
]
RATE_LIMIT = re.compile(r"usage limit|rate limit|hit your limit|limit reached", re.I)


def hidden_paths(args):
    """Everything in the repo except the graph's data folder.

    Walks from the repo root down to the data folder and hides every sibling on the way: the
    scripts, other graphs, the questions with their gold answers, .env and all results (not
    just this --out, so one batch can't read another's answers).
    """
    hidden, folder = [], args.cwd
    for part in args.data.relative_to(args.cwd).parts:
        hidden += [entry for entry in folder.iterdir() if entry.name != part]
        folder = folder / part
    # Also hide these even if they didn't exist yet when the list was built.
    for path in (args.out, args.cwd / "results", args.cwd / ".claude",
                 *(args.data / name for name in NON_GRAPH_FILES)):
        if path not in hidden:
            hidden.append(path)
    return hidden


def session_settings(args):
    """Settings that confine each session to the graph's data, enforced by Claude Code, not the model.

    File tools: with dontAsk, reads are allowed only inside the working folder; the deny rules
    then hide everything in it except the data (see hidden_paths).
    Bash: runs in the OS sandbox, which can read only the data folder under $HOME and has
    no network.
    """
    cwd, data, hidden = args.cwd, args.data, hidden_paths(args)
    deny = [f"{tool}(/{path}{'' if path.is_file() else '/**'})"
            for path in hidden for tool in ("Read", "Grep", "Glob")]
    return {
        "autoMemoryEnabled": False,
        # Bash is allowed outright because every command runs inside the sandbox below;
        # otherwise dontAsk refuses pipelines with redirects, loops or process substitution.
        "permissions": {"allow": ["Bash", *(f"{tool}(/{data}/**)" for tool in ("Read", "Grep", "Glob"))],
                        "deny": deny},
        "sandbox": {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"allowedDomains": []},
            # The repo root must stay readable or Python can't start (it scans the cwd for
            # imports); the more specific denyRead entries hide everything but the data within it.
            # denyWrite on the repo stops one session leaving notes for the next; scratch
            # files still work in the sandbox's own $TMPDIR.
            "filesystem": {"denyRead": ["~/", *map(str, hidden)], "allowRead": [str(cwd)],
                           "denyWrite": [str(cwd)]},
        },
    }


def find_claude():
    found = shutil.which("claude")
    if found:
        return found
    pattern = os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def parse_args(description=None, codex_model=None):
    parser = argparse.ArgumentParser(description=description or __doc__.splitlines()[0])
    parser.add_argument("graph", choices=sorted(GRAPHS), help="knowledge graph in source_knowledge_graphs/")
    parser.add_argument("questions", help="point_questions or filtering_questions (or point, filtering), "
                                          "or a path to a .jsonl or .txt question file")
    parser.add_argument("--out", type=Path,
                        help="results folder (default: results/<graph>/<set>/agentic_system/<model>; "
                             "sessions are denied access to it)")
    parser.add_argument("--model", default=codex_model or "sonnet",
                        choices=[codex_model] if codex_model else None)
    parser.add_argument("--start", type=int, default=1, help="1-based question to start at")
    parser.add_argument("--limit", type=int, help="number of questions to run")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-budget-usd", type=float,
                        help="unavailable with a Codex login" if codex_model else None)
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per question")
    parser.add_argument("--force", action="store_true", help="re-run questions already done")
    if codex_model:
        for kind in ("input", "cached-input", "output"):
            parser.add_argument(f"--{kind}-usd-per-million", type=float,
                                help=f"USD per million {kind} tokens for an estimated API cost")
    args = parser.parse_args()
    graph = GRAPHS[args.graph]
    args.cwd = REPO_ROOT
    args.data = DATA_ROOT / args.graph
    if not args.data.is_dir():
        parser.error(f"{args.data} not found; download the graphs first (see README.md, Step 1).")
    # Where the session sees the data, relative to its cwd. Claude sessions run in the repo itself;
    # Codex and Vibe sessions get a copy in a scratch workspace, at the original runs' path.
    args.session_data = Path(graph["session_data"]) if codex_model else args.data.relative_to(args.cwd)
    if args.questions in QUESTION_SETS:
        question_set = QUESTION_SETS[args.questions]
        questions = (REPO_ROOT / "qa_generation_outputs" / args.graph / "generated_questions"
                     / QUESTIONS_MODEL / f"{question_set}.jsonl")
    else:
        questions = Path(args.questions).expanduser()
        question_set = questions.stem
    if not questions.is_file():
        parser.error(f"question file {questions} not found")
    args.questions = questions.resolve()
    if args.out is None:
        args.out = (REPO_ROOT / "results" / graph["results"] / question_set / "agentic_system"
                    / args.model)
    args.out = args.out.expanduser().resolve()
    if codex_model and args.max_budget_usd is not None:
        parser.error("Codex does not report a live USD cost to enforce --max-budget-usd")
    if codex_model and min(args.start, args.max_turns, args.timeout) < 1:
        parser.error("--start, --max-turns and --timeout must be positive")
    if codex_model:
        rates = [args.input_usd_per_million, args.cached_input_usd_per_million,
                 args.output_usd_per_million]
        if any(rate is not None for rate in rates):
            if any(rate is None or not math.isfinite(rate) or rate < 0 for rate in rates):
                parser.error("supply all three token prices as finite, nonnegative USD amounts")
    return args


def probe_targets(args, runner):
    """Repo files a Codex or Vibe session must not be able to read; their sandbox probes try each."""
    original = next(path for path in sorted(args.data.iterdir())
                    if path.is_file() and path.name not in NON_GRAPH_FILES)
    results = next(REPO_ROOT.glob("results/*/*/*/*/summary.jsonl"), REPO_ROOT / "results")
    return [args.questions, Path(runner).resolve(), SCRIPT_DIR / "run_questions.py", original,
            REPO_ROOT / "README.md", REPO_ROOT / ".env", results]


def read_questions(path):
    """The questions in file order: the "question" field of a .jsonl file, or one per line.

    The .jsonl records are the gold QA pairs. Only the question text is taken from them; the
    answer and every other field are dropped here and never reach a session (the sessions can't
    read the file itself either, see probe_targets).
    """
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if path.suffix == ".jsonl":
        questions = []
        for line in lines:
            if line:
                question = json.loads(line).get("question")
                if not isinstance(question, str) or not question.strip():
                    sys.exit(f"{path}: a record has no question text")
                questions.append(question.strip())
        return questions
    return [line for line in lines if line and not line.startswith("#")]


def build_command(claude, args):
    command = [
        claude, "-p",
        "--model", args.model,
        "--output-format", "stream-json", "--verbose",
        "--tools", TOOLS,
        "--disallowedTools", *DISALLOWED,
        "--permission-mode", "dontAsk",
        "--settings", json.dumps(session_settings(args)),
        # Skip user-level settings (~/.claude/settings.json) so every session runs with the same defaults.
        "--setting-sources", "project,local",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--append-system-prompt", system_append(args),
        "--max-turns", str(args.max_turns),
    ]
    if args.max_budget_usd is not None:
        command += ["--max-budget-usd", str(args.max_budget_usd)]
    return command


def read_events(path):
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def result_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, dict) and item.get("type") == "image":
                parts.append("[image]")
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def build_trace(events):
    """Pair each tool_use with its tool_result, in call order; keep assistant text too."""
    steps, by_id = [], {}
    for event in events:
        if event.get("type") not in ("assistant", "user"):
            continue
        content = (event.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            kind = block.get("type")
            if event["type"] == "assistant" and kind == "text" and block.get("text", "").strip():
                steps.append({"type": "text", "text": block["text"]})
            elif event["type"] == "assistant" and kind == "thinking" and block.get("thinking"):
                steps.append({"type": "thinking", "text": block["thinking"]})
            elif kind == "tool_use":
                step = {"type": "tool_call", "index": sum(s["type"] == "tool_call" for s in steps) + 1,
                        "id": block.get("id"), "tool": block.get("name"),
                        "input": block.get("input"), "result": None, "is_error": None}
                by_id[block.get("id")] = step
                steps.append(step)
            elif kind == "tool_result":
                step = by_id.get(block.get("tool_use_id"))
                if step is not None:
                    step["result"] = result_text(block.get("content"))
                    step["is_error"] = bool(block.get("is_error"))
    return steps


def parse_answer(text):
    if not isinstance(text, str):
        return None
    candidates = [text.strip()]
    candidates += re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def write_trace_md(steps, answer_text, path):
    out = []
    for step in steps:
        if step["type"] == "text":
            out.append(f"**Assistant**\n\n{step['text']}")
        elif step["type"] == "thinking":
            out.append(f"**Thinking**\n\n{step['text']}")
        else:
            status = {None: "incomplete", True: "ERROR", False: "ok"}[step["is_error"]]
            if step.get("durationMs") is not None:
                status += f", {step['durationMs']} ms"
            out.append(f"### {step['index']}. {step['tool']} ({status})\n\n```json\n"
                       f"{json.dumps(step['input'], indent=2, ensure_ascii=False)}\n```\n\n"
                       f"```\n{step['result']}\n```")
    out.append(f"## Final answer\n\n```\n{answer_text}\n```")
    path.write_text("\n\n".join(out) + "\n", encoding="utf-8")


def write_prompt(question, folder, args):
    folder.mkdir(parents=True, exist_ok=True)
    prompt = PROMPT_TEMPLATE.format(data=args.session_data, question=question)
    (folder / "question.txt").write_text(question + "\n", encoding="utf-8")
    (folder / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    return prompt


def run_question(question, folder, command, args):
    prompt = write_prompt(question, folder, args)
    transcript = folder / "transcript.jsonl"
    error, exit_code, stderr = None, None, ""

    # The prompt goes in on stdin so it can't be mistaken for a flag.
    with transcript.open("w", encoding="utf-8") as output:
        try:
            completed = subprocess.run(
                command, input=prompt, stdout=output, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", cwd=args.cwd, timeout=args.timeout,
                env={**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"})
            exit_code, stderr = completed.returncode, completed.stderr.strip()
            if exit_code != 0:
                error = stderr or f"exit code {exit_code}"
        except subprocess.TimeoutExpired:
            error = f"timed out after {args.timeout} seconds"
    if stderr:
        (folder / "stderr.txt").write_text(stderr + "\n", encoding="utf-8")

    events = read_events(transcript)
    final = next((e for e in reversed(events) if e.get("type") == "result"), None) or {}
    if not final:
        error = error or "no result event in the output"
    elif final.get("is_error"):
        error = error or final.get("result") or final.get("subtype") or "run reported an error"

    answer_text = final.get("result")
    answer = parse_answer(answer_text)
    return save_artifacts(question, folder, build_trace(events), answer_text, answer, error,
                          exit_code, final.get("session_id"),
                          next((e.get("model") for e in events if e.get("subtype") == "init"), None),
                          final.get("total_cost_usd"), final.get("num_turns"),
                          final.get("duration_ms"), final.get("permission_denials"))


def save_artifacts(question, folder, steps, answer_text, answer, error, exit_code, session_id,
                   model, total_cost_usd, num_turns, duration_ms, permission_denials, metrics=None):
    tool_calls = [s for s in steps if s["type"] == "tool_call"]

    (folder / "answer.json").write_text(
        json.dumps(answer if answer is not None else {"raw": answer_text}, indent=2,
                   ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "trace.json").write_text(json.dumps(
        {"question": question, "steps": steps, "final_text": answer_text, "final_json": answer},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_trace_md(steps, answer_text, folder / "trace.md")

    tool_counts = {}
    for call in tool_calls:
        tool_counts[call["tool"]] = tool_counts.get(call["tool"], 0) + 1
    result = {
        "question": question,
        "ok": error is None,
        "error": error,
        "answer": answer,
        "answer_parsed": answer is not None,
        "exit_code": exit_code,
        "session_id": session_id,
        "model": model,
        "total_cost_usd": total_cost_usd,
        "num_turns": num_turns,
        "duration_ms": duration_ms,
        "tool_calls": len(tool_calls),
        "tool_errors": sum(bool(c["is_error"]) for c in tool_calls),
        "tool_counts": tool_counts,
        "permission_denials": permission_denials,
    }
    if metrics:
        result.update(metrics)
    pending = folder / f".result.{os.getpid()}.tmp"
    pending.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(folder / "result.json")
    return result


def main():
    args = parse_args()
    claude = find_claude()
    if not claude:
        sys.exit("Couldn't find the claude CLI on PATH or in the VS Code extension.")

    prepare_output(args)  # before build_command, so the new --out exists and is hidden
    command = build_command(claude, args)
    run_batch(args, lambda question, folder: run_question(question, folder, command, args))


def prepare_output(args):
    if args.out in (args.data, *args.data.parents) or args.data in args.out.parents:
        sys.exit(f"--out must be a separate folder, e.g. results/<graph>/<set>/agentic_system/<name>, "
                 f"not inside or above {args.data}.")
    args.out.mkdir(parents=True, exist_ok=True)


def run_batch(args, run_one, expected_model=None):
    if expected_model:
        for saved in args.out.glob("[0-9][0-9][0-9]/result.json"):
            previous = json.loads(saved.read_text(encoding="utf-8"))
            if previous.get("model") != expected_model:
                sys.exit(f"{saved} belongs to another model; choose a separate --out folder.")

    questions = read_questions(args.questions)
    numbered = list(enumerate(questions, start=1))[args.start - 1:]
    if args.limit:
        numbered = numbered[:args.limit]
    results = []

    for number, question in numbered:
        folder = args.out / f"{number:03d}"
        saved = folder / "result.json"
        label = f"[{number}/{len(questions)}]"
        if saved.exists() and not args.force:
            previous = json.loads(saved.read_text(encoding="utf-8"))
            if previous.get("ok") and previous.get("question") == question:
                print(f"{label} already done, skipping", flush=True)
                results.append(previous)
                continue

        print(f"{label} {question[:80]}...", flush=True)
        result = run_one(question, folder)
        results.append(result)
        if result["ok"]:
            cost = "" if result["total_cost_usd"] is None else f"  ${result['total_cost_usd']}"
            print(f"    ok  answer={json.dumps(result['answer'], ensure_ascii=False)}  "
                  f"tools={result['tool_calls']}{cost}", flush=True)
        else:
            print(f"    FAILED: {result['error']}", flush=True)
            if RATE_LIMIT.search(str(result["error"])):
                print("Usage limit reached; stopping. Re-run the same command later to resume.")
                break

    # Rebuild from every saved result so partial runs (--start/--limit) accumulate.
    pending = args.out / f".summary.{os.getpid()}.tmp"
    with pending.open("w", encoding="utf-8") as summary:
        for saved in sorted(args.out.glob("[0-9][0-9][0-9]/result.json")):
            summary.write(saved.read_text(encoding="utf-8").replace("\n", " ").strip() + "\n")
    pending.replace(args.out / "summary.jsonl")

    failed = sum(not r["ok"] for r in results)
    print(f"Finished: {len(results) - failed} ok, {failed} failed. Results in {args.out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
