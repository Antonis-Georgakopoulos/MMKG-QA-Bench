#!/usr/bin/env python3
"""Run each question in a fresh Mistral Vibe session (Mistral's own agent) with Mistral Small 3.2.

    python3 QA_baselines/agentic/run_questions_vibe.py DB15K point_questions --limit 2

Uses the Vibe CLI headless mode with its own system prompt, tools and defaults, pinned to
VIBE_VERSION, plus the same session instructions as the other runners (appended to Vibe's
prompt). Only the model is configured: Mistral Small 3.2 (API_MODEL) through Mistral's
OpenAI-compatible chat API. Web tools, MCP, connectors, telemetry and update checks are off.
Same prompt, data path (run_questions.GRAPHS "session_data"), numbering, result files and
resume behavior as the other runners. Results go to
results/<graph>/<set>/agentic_system/vibe-mistral-small-3.2 by default.

Vibe reaches the Mistral API only through a relay in this process, on loopback. The relay adds
the API key (the session never sees it) and records every model request and response, so
traces are complete even after Vibe compacts the conversation (model_calls.jsonl).
Vibe has no OS sandbox of its own, so each session runs under macOS sandbox-exec: it can read
only its own copy of the data (read-only) plus the Python and Vibe installation, write only to
its per-question scratch folder, and has no network except the relay. A probe checks this
before each question is sent. Requires uvx and MISTRAL_API_KEY in the environment or the
repository .env.
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import run_questions as batch
from run_questions_codex import SANDBOX_PROBE, stage_dataset

MODEL = "mistral-small-3.2"  # recorded in result.json and used in the results folder name
API_MODEL = "mistral-small-2506"  # Mistral Small 3.2 on the Mistral API
RUN_NAME = "vibe-" + MODEL
VIBE_VERSION = "3.2.1"
UPSTREAM = "https://api.mistral.ai"
API_KEY_NAME = "MISTRAL_API_KEY"
HOME = Path.home().resolve()


def api_key():
    """MISTRAL_API_KEY from the environment, else from the repository's .env file."""
    key = os.environ.get(API_KEY_NAME)
    env_file = batch.REPO_ROOT / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == API_KEY_NAME:
                key = value.strip().strip("'\"")
    if not key:
        sys.exit(f"{API_KEY_NAME} is not set; export it or add it to {env_file}")
    return key

# Also refuse the run if a TCP connection to a public address gets through.
PROBE = SANDBOX_PROBE + """
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5).close()
except OSError:
    pass
else:
    raise SystemExit("outbound TCP was not blocked")
"""


def vibe_config(base):
    deny = [rule[len("Bash("):-len(":*)")] for rule in batch.DISALLOWED if rule.startswith("Bash(")]
    return f"""\
active_model = "mistral"
enable_telemetry = false
enable_update_checks = false
enable_auto_update = false
enable_mcp = false
enable_connectors = false
enable_notifications = false
disabled_tools = ["connector_web_search_*"]

[session_logging]
generate_titles = false

[[providers]]
name = "mistral"
api_base = "{base}"
api_key_env_var = "KG_RELAY_KEY"
api_style = "openai"
backend = "generic"
# The OpenAI chat spec allows only text in tool results, so for a generic provider Vibe
# replaces images read with read_file by "[Image]" unless this is set. The Mistral API accepts
# them (Vibe's Mistral backend always sends them), and the model must see the graph's images.
tool_result_images = true

# Facts about the model, not tuning: Small 3.2 accepts images and has a 128k context.
# Temperature 0.15 is Mistral's recommendation for Small 3.2 (model card). Vibe's 1.0 default
# is meant for its own reasoning models; for catalog models it uses Mistral's value instead.
[[models]]
name = "{API_MODEL}"
provider = "mistral"
alias = "mistral"
temperature = 0.15
supports_images = true
max_context_length = 131072
input_price = 0
output_price = 0

# Same command deny list as the Claude and Codex runners.
[tools.bash]
denylist = {json.dumps(deny)}
"""


class Relay:
    """Forwards Vibe's model calls to the Mistral API with the real key and records each exchange."""

    def __init__(self, key):
        self.token = "kg-" + secrets.token_urlsafe(24)
        self.calls = None
        lock = threading.Lock()
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def handle_one(self, body):
                auth = self.headers.get("Authorization")
                if (auth != f"Bearer {relay.token}"
                        or not self.path.startswith(("/v1/chat/completions", "/v1/models"))):
                    self.send_error(403)
                    return
                request = urllib.request.Request(
                    UPSTREAM + self.path, data=body, method=self.command,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                             "Accept": self.headers.get("Accept", "*/*")})
                started = time.time()
                try:
                    with urllib.request.urlopen(request, timeout=900) as response:
                        status, data = response.status, response.read()
                        ctype = response.headers.get("Content-Type", "")
                except urllib.error.HTTPError as exc:
                    status, data, ctype = exc.code, exc.read(), exc.headers.get("Content-Type", "")
                except Exception as exc:  # dropped or cut-off upstream reply: let Vibe retry
                    status, data, ctype = 502, f"relay: {exc!r}".encode(), "text/plain"
                if body is not None:
                    with lock:
                        # A late reply to a stopped question carries that question's token:
                        # keep it out of the next question's record.
                        if relay.calls is not None and auth == f"Bearer {relay.token}":
                            relay.calls.append({
                                "started": started, "seconds": round(time.time() - started, 3),
                                "status": status, "request": json.loads(body),
                                "response": data.decode("utf-8", "replace")})
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Vibe stopped (time limit) before the reply arrived

            def do_POST(self):
                self.handle_one(self.rfile.read(int(self.headers.get("Content-Length", 0))))

            def do_GET(self):
                self.handle_one(None)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def find_vibe():
    """The pinned Vibe release via uv: (vibe executable, folders it needs to read)."""
    try:
        prefix = subprocess.run(
            ["uvx", "--python", "3.13", "--from", f"mistral-vibe=={VIBE_VERSION}", "python", "-c",
             "import sys; print(sys.prefix); print(sys.base_prefix)"],
            capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Couldn't get mistral-vibe {VIBE_VERSION} with uvx: {exc}")
    env, python = (Path(p).resolve() for p in prefix)
    vibe = env / "bin" / "vibe"
    version = subprocess.run([vibe, "--version"], capture_output=True, text=True).stdout.split()
    if VIBE_VERSION not in version:
        sys.exit(f"Expected Vibe {VIBE_VERSION}, got {' '.join(version)}")
    return vibe, [env, python]


# Read access outside the Vibe install and the question's own folder: the OS only. Not the
# home folder, /tmp, other temp folders, /Volumes, /opt or /Applications.
SYSTEM_READ = ["/System", "/usr", "/bin", "/sbin", "/Library", "/private/etc", "/etc", "/dev",
               "/private/var/db", "/var/db"]


def sandbox_profile(private, data, readable, port):
    """Reads denied except the OS, the Vibe install and this question's folder; data
    read-only; no network except the relay on loopback."""
    allow_read = " ".join(f'(subpath "{p}")' for p in [*SYSTEM_READ, *readable, private])
    return f"""(version 1)
(allow default)
(deny file-read*)
(allow file-read-metadata)
(allow file-read* (literal "/") {allow_read})
(deny file-write*)
(allow file-write* (subpath "{private}") (regex #"^/dev/"))
(deny file-write* (subpath "{data}"))
(deny network*)
(allow network-outbound (remote ip "localhost:{port}"))
(allow network* (local unix-socket) (remote unix-socket (subpath "{private}")))
"""


def parse_stream(text):
    """An SSE chat-completions response: (message text, tool calls, usage)."""
    content, calls, usage = [], {}, None
    for line in text.splitlines():
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        try:
            chunk = json.loads(line[5:])
        except ValueError:
            continue
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                slot["id"] = call.get("id") or slot["id"]
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
    return "".join(content), [calls[i] for i in sorted(calls)], usage


def tool_text(content):
    if isinstance(content, list):
        return "\n".join(part.get("text", "[image]" if part.get("type") == "image_url" else f"[{part.get('type')}]")
                         for part in content)
    return content or ""


def build_steps(calls):
    """Steps from the recorded model calls. Only agent turns (requests offering tools) count;
    other requests, such as Vibe's own compaction summaries, are left out of the trace."""
    steps, by_id, answer, turns = [], {}, None, 0
    for call in calls:
        if not call["request"].get("tools"):
            continue
        for message in call["request"].get("messages", []):
            step = by_id.get(message.get("tool_call_id")) if message.get("role") == "tool" else None
            if step is not None and step["result"] is None:
                text = tool_text(message.get("content"))
                step["result"] = text
                step["is_error"] = (text.startswith(f"{step['tool']} failed")
                                    or ('"returncode":' in text and '"returncode":0' not in text))
        if call["status"] != 200:
            steps.append({"type": "text", "text": f"[model request failed: HTTP {call['status']}] {call['response'][:500]}"})
            continue
        turns += 1
        text, tool_calls, _ = parse_stream(call["response"])
        if text.strip():
            steps.append({"type": "text", "text": text})
        for tool_call in tool_calls:
            try:
                inputs = json.loads(tool_call["arguments"])
            except ValueError:
                inputs = tool_call["arguments"]
            step = {"type": "tool_call", "index": len(by_id) + 1, "id": tool_call["id"],
                    "tool": tool_call["name"], "input": inputs, "result": None, "is_error": None}
            steps.append(step)
            by_id[tool_call["id"]] = step
        answer = text.strip() or None if not tool_calls else None
    return steps, answer, turns


def run_question(question, folder, args, vibe, readable, template, relay):
    (folder / "result.json").unlink(missing_ok=True)
    prompt = batch.write_prompt(question, folder, args)
    start = time.monotonic()
    error, exit_code, export, effects = None, None, {}, []
    with tempfile.TemporaryDirectory(prefix="kg-vibe-") as name:
        private = Path(name).resolve()
        workspace, home, tmp, output = (private / p for p in ("workspace", "vibe", "tmp", "output"))
        for path in (workspace, home, tmp):
            path.mkdir()
        # A clone of the staged data (instant on APFS), so files from one question never
        # reach the next. The session can write next to the data but not into it.
        data = workspace / args.session_data
        data.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-cR", str(template), str(data)], check=True)
        (home / "config.toml").write_text(vibe_config(f"http://127.0.0.1:{relay.port}/v1"), encoding="utf-8")
        # The same session instructions the Claude and Codex runners give, appended to
        # Vibe's own system prompt (an agent's "instructions" add to it, never replace it).
        (home / "agents").mkdir()
        (home / "agents" / "benchmark.toml").write_text(
            f'description = "Offline knowledge-graph benchmark"\n'
            f'instructions = {json.dumps(batch.system_append(args))}\n', encoding="utf-8")
        (private / "prompt.txt").write_text(prompt, encoding="utf-8")
        profile = private / "sandbox.sb"
        profile.write_text(sandbox_profile(private, data, readable, relay.port), encoding="utf-8")
        relay.token = "kg-" + secrets.token_urlsafe(24)  # new per question, see Relay
        env = {"HOME": str(HOME), "PATH": f"{vibe.parent}:/usr/bin:/bin:/usr/sbin:/sbin",
               "LANG": "en_US.UTF-8", "TMPDIR": str(tmp), "VIBE_HOME": str(home),
               "KG_RELAY_KEY": relay.token}
        sandboxed = ["sandbox-exec", "-f", str(profile)]

        # Fail before sending the question if the sandbox is missing or too broad.
        # Canaries in /tmp and in the user's temp folder (where other runs keep files).
        canaries = []
        for folder_ in (Path("/private/tmp"), private.parent):
            handle, canary = tempfile.mkstemp(prefix="kg-vibe-canary-", dir=folder_)
            os.close(handle)
            canaries.append(Path(canary))
        hidden = [*batch.probe_targets(args, Path(__file__)),
                  HOME / ".vibe/config.toml", HOME / ".codex/auth.json", *canaries]
        probe = subprocess.run([*sandboxed, str(vibe.parent / "python"), "-I", "-c", PROBE,
                                str(args.session_data), *map(str, hidden)],
                               cwd=workspace, env=env, capture_output=True, text=True)
        for canary in canaries:
            canary.unlink()
        if probe.returncode != 0:
            sys.exit(f"Sandbox probe failed: {probe.stderr.strip() or probe.stdout.strip()}")

        relay.calls = []
        command = [*sandboxed, str(vibe), "--workdir", str(workspace), "--trust",
                   "--prompt-file", str(private / "prompt.txt"), "--output", "json",
                   "--agent", "benchmark", "--approval-policy", "auto-approve",
                   "--max-turns", str(args.max_turns), "--time-limit", str(args.timeout),
                   "--output-dir", str(output)]
        with (folder / "stderr.txt").open("w", encoding="utf-8") as stderr:
            try:
                completed = subprocess.run(command, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=stderr, text=True,
                                           timeout=args.timeout + 120)
                exit_code = completed.returncode
                effects = [e for e in json.loads(completed.stdout or "[]") if e.get("type") == "effect"]
            except subprocess.TimeoutExpired:
                error = f"timed out after {args.timeout} seconds"
            except ValueError:
                error = "Vibe printed output that is not JSON"
        calls, relay.calls = relay.calls, None
        try:
            export = json.loads((output / "export.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            error = error or f"Vibe left no session export ({exc})"
        if export.get("outcome") not in (None, "finished"):
            error = error or f"Vibe stopped: {export.get('stop_reason') or export.get('outcome')}"
        elif export.get("error"):
            error = error or str(export["error"])
        elif exit_code not in (0, None):
            error = error or f"Vibe exited with code {exit_code}"
        if export:
            (folder / "export.json").write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
        # Every model request and response, exactly as exchanged.
        with (folder / "model_calls.jsonl").open("w", encoding="utf-8") as stream:
            for call in calls:
                line = json.dumps(call, ensure_ascii=False)
                if len(line) > 5_000_000:  # mostly base64 images
                    line = json.dumps({**call, "request": "[omitted: over 5 MB]"}, ensure_ascii=False)
                stream.write(line + "\n")

    stderr_path = folder / "stderr.txt"
    noise = "Reading API keys from the macOS Keychain"
    if all(noise in line for line in stderr_path.read_text(encoding="utf-8").splitlines()):
        stderr_path.unlink()
    elif error:
        error += f" (see {stderr_path})"
    steps, answer_text, turns = build_steps(calls)
    if not error and not answer_text:
        error = "Vibe finished without a final answer"
    (folder / "transcript.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in steps), encoding="utf-8")
    usage = export.get("usage") or {}
    answer_ms = None
    if export.get("started_at") and export.get("ended_at"):
        answer_ms = round((datetime.fromisoformat(export["ended_at"].replace("Z", "+00:00"))
                           - datetime.fromisoformat(export["started_at"].replace("Z", "+00:00")))
                          .total_seconds() * 1000)
    estimate = None
    if args.input_usd_per_million is not None and usage:
        estimate = ((usage["input_tokens"] - usage.get("cached_input_tokens", 0)) * args.input_usd_per_million
                    + usage.get("cached_input_tokens", 0) * args.cached_input_usd_per_million
                    + usage["output_tokens"] * args.output_usd_per_million) / 1_000_000
    metrics = {
        "input_tokens": usage.get("input_tokens"), "cached_input_tokens": usage.get("cached_input_tokens"),
        "cache_write_input_tokens": None, "output_tokens": usage.get("output_tokens"),
        "reasoning_output_tokens": None, "total_tokens": usage.get("total_tokens"),
        "token_usage_source": "vibe export.json" if usage else None,
        "answer_duration_ms": answer_ms,
        # Native operations Vibe ran (shell commands, file reads/writes), as with Codex.
        "operations": sum(e.get("title", "").startswith("file_system.") for e in effects),
        "model_requests": len(calls),
        "estimated_cost_usd": estimate,
        "cost_status": "estimated" if estimate is not None else "unavailable",
        "agent": f"mistral-vibe {VIBE_VERSION}", "stop_reason": export.get("outcome"),
    }
    return batch.save_artifacts(
        question, folder, steps, answer_text, batch.parse_answer(answer_text), error, exit_code,
        export.get("session_id"), MODEL, None, export.get("steps", turns), round((time.monotonic() - start) * 1000), [],
        metrics=metrics)


def main():
    args = batch.parse_args(__doc__.splitlines()[0], codex_model=RUN_NAME)
    if args.data.resolve() != args.data or args.data in args.questions.parents:
        sys.exit(f"Use a real {args.data} directory (no symlinks) and keep the question list outside it.")
    if not shutil.which("sandbox-exec"):
        sys.exit("sandbox-exec (macOS) is required to isolate Vibe sessions.")
    relay = Relay(api_key())
    vibe, readable = find_vibe()
    batch.prepare_output(args)
    with tempfile.TemporaryDirectory(prefix="kg-vibe-data-") as name:
        staged = Path(name).resolve()
        stage_dataset(args, staged)
        template = staged / args.session_data
        batch.run_batch(args, lambda q, f: run_question(q, f, args, vibe, readable, template, relay),
                        expected_model=MODEL)


if __name__ == "__main__":
    main()
