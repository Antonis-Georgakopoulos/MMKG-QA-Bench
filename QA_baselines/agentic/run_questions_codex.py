#!/usr/bin/env python3
"""Run each question in a fresh, data-only Codex session with gpt-6-luna.

    python3 QA_baselines/agentic/run_questions_codex.py DB15K point_questions --limit 2

Uses your Codex login and the same prompt, artifact formats, numbering and resume
behavior as run_questions.py. Requires a Codex CLI with named permission profiles
and app-server raw events. Only the controller connects to the model service.
Each question gets a scratch workspace holding only a copy of source_knowledge_graphs/<graph>,
at the path the original runs used (run_questions.GRAPHS "session_data", e.g. data/DB15K).
Results go to
results/<graph>/<set>/agentic_system/gpt-6-luna by default.
--max-turns counts model responses within a question (default 40). Records input,
cached input, output and reasoning tokens, answer time, and operation timings.
For an estimated API cost, supply --input-usd-per-million,
--cached-input-usd-per-million and --output-usd-per-million. Subscription sessions
do not report per-question dollar charges or enforce dollar budgets.
"""
import asyncio
import fcntl
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import run_questions as batch

MODEL = "gpt-6-luna"
DISABLE = ("apps", "plugins", "remote_plugin", "hooks", "memories", "multi_agent",
           "multi_agent_v2", "browser_use", "computer_use", "image_generation",
           "shell_snapshot", "code_mode", "goals", "skill_search")

# UDP connect checks the route without sending a datagram. Refuse the run if
# the OS allows a public route, a read outside the workspace, or dataset writes.
SANDBOX_PROBE = """
import errno, os, socket, sys
data = sys.argv[1]
with os.scandir(data) as entries:
    assert next(entries, None) is not None, "empty dataset"
for path in sys.argv[2:]:
    try:
        with open(path, "rb") as stream:
            stream.read(1)
    except (PermissionError, FileNotFoundError):
        continue
    raise SystemExit("unexpected read access: " + path)
try:
    with open(os.path.join(data, ".write-probe"), "xb"):
        pass
except PermissionError:
    pass
else:
    raise SystemExit("dataset is writable")
try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        status = sock.connect_ex(("192.0.2.1", 9))
except PermissionError as exc:
    status = exc.errno
if status not in (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EHOSTUNREACH):
    raise SystemExit("outbound socket was not blocked: " + str(status))
"""


def find_codex():
    cli = shutil.which("codex")
    if cli:
        return cli
    extensions = Path.home() / ".vscode/extensions"
    candidates = list(extensions.glob("openai.chatgpt-*/bin/*/codex"))
    if not candidates:
        sys.exit("Couldn't find codex on PATH or in the VS Code extension.")
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def stage_dataset(args, workspace):
    # Exclude agent settings and files that are not part of the graph (download manifest and
    # log), and never follow a link to a file outside the dataset.
    excluded = {args.data / name for name in batch.NON_GRAPH_FILES}

    def ignore(directory, names):
        for name in names:
            if not name.startswith(".") and (Path(directory) / name).is_symlink():
                raise ValueError(f"Cannot isolate a dataset containing a symlink: {Path(directory) / name}")
        return [name for name in names if name.startswith(".") or Path(directory) / name in excluded]

    shutil.copytree(args.data, workspace / args.session_data, ignore=ignore)


def session_command(codex, workspace, private):
    state = private / "codex"
    state.mkdir()
    auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    if auth.is_file():
        (state / "auth.json").symlink_to(auth.resolve())
    scratch = private / "scratch"
    scratch.mkdir()
    files = {":root": "deny", ":minimal": "read", ":slash_tmp": "deny", ":tmpdir": "deny",
             str(workspace): "read", str(scratch): "write", str(state): "deny"}
    search_path = "/usr/bin:/bin"
    # macOS /usr/bin/python3 is an xcrun shim. Use the system interpreter directly.
    developer = Path("/Library/Developer/CommandLineTools")
    if (developer / "usr/bin/python3").exists():
        files[str(developer)] = "read"
        search_path = f"{developer}/usr/bin:{search_path}"
    rg = shutil.which("rg", path=os.pathsep.join([str(Path(codex).parent), os.environ.get("PATH", "")]))
    if rg:
        bindir = private / "bin"
        bindir.mkdir()
        shutil.copy2(rg, bindir / "rg")
        files[str(bindir)] = "read"
        search_path = f"{bindir}:{search_path}"

    # Preserve the Claude runner's explicit Bash deny list in the isolated CLI
    # rules. The network and filesystem policies also apply inside shell scripts.
    rules = state / "rules"
    rules.mkdir()
    commands = [rule[len("Bash("):-len(":*)")] for rule in batch.DISALLOWED if rule.startswith("Bash(")]
    (rules / "default.rules").write_text("".join(
        f'prefix_rule(pattern=[{json.dumps(name)}], decision="forbidden")\n' for name in commands
    ), encoding="utf-8")
    for name in commands:
        for directory in search_path.split(os.pathsep):
            executable = Path(directory) / name
            if executable.is_file():
                files[str(executable.resolve())] = "deny"

    # :read-only alone permits reading the rest of the user's machine.
    fs_table = ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in files.items())
    settings = [
        f"permissions.kg.filesystem = {{ {fs_table} }}", "permissions.kg.network.enabled=false",
        'default_permissions="kg"', 'approval_policy="never"', 'web_search="disabled"',
        "project_doc_max_bytes=0", "skills.bundled.enabled=false", "features.skip_host_skill_discovery=true",
        'shell_environment_policy.inherit="none"',
        f'shell_environment_policy.set={{PATH={json.dumps(search_path)}, TMPDIR={json.dumps(str(scratch))}}}',
    ]
    command = [codex, "--no-daemon", "app-server", "--stdio", "--strict-config"]
    for setting in settings:
        command.extend(["-c", setting])
    for feature in DISABLE:
        command.extend(["--disable", feature])
    # The controller can authenticate. Model commands inherit only the explicit
    # shell environment above. Do not load settings, plugins or sessions from the login home.
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR", "OPENAI_API_KEY") if k in os.environ}
    env.update(CODEX_HOME=str(state), SHELL="/bin/bash")
    return command, env


class CodexSession:
    def __init__(self, transcript, max_turns):
        self.transcript = transcript
        self.max_turns = max_turns
        self.session_id = None
        self.steps = []
        self.calls = {}
        self.denials = []
        self.num_turns = 0
        self.answer_text = None
        self.exit_code = None
        self.request_id = 0
        self.response_usage = {}
        self.token_usage = None
        self.answer_duration_ms = None

    def metrics(self, rates=None):
        usage = self.token_usage
        source = "thread/tokenUsage/updated" if usage else "rawResponse/completed"
        if usage is None and self.response_usage:
            usage = {key: sum(item.get(key, 0) for item in self.response_usage.values())
                     for key in next(iter(self.response_usage.values()))}
        names = {"inputTokens": "input_tokens", "cachedInputTokens": "cached_input_tokens",
                 "cacheWriteInputTokens": "cache_write_input_tokens", "outputTokens": "output_tokens",
                 "reasoningOutputTokens": "reasoning_output_tokens", "totalTokens": "total_tokens"}
        tokens = {name: usage.get(key) if usage else None for key, name in names.items()}
        estimate = None
        if (rates and usage and not usage.get("cacheWriteInputTokens")
                and all(tokens[k] is not None for k in ("input_tokens", "cached_input_tokens", "output_tokens"))):
            estimate = ((tokens["input_tokens"] - tokens["cached_input_tokens"]) * rates["input"]
                        + tokens["cached_input_tokens"] * rates["cached_input"]
                        + tokens["output_tokens"] * rates["output"]) / 1_000_000
        operations = [step for step in self.calls.values()
                      if step["tool"] in ("commandExecution", "imageView", "fileChange")]
        return {**tokens, "token_usage_source": source if usage else None,
                "answer_duration_ms": self.answer_duration_ms, "operations": len(operations),
                "estimated_cost_usd": estimate, "cost_rates_usd_per_million": rates,
                "cost_status": "estimated" if estimate is not None else "unavailable"}

    def add_call(self, call_id, tool, inputs):
        step = {"type": "tool_call", "index": len(self.calls) + 1, "id": call_id,
                "tool": tool, "input": inputs, "result": None, "is_error": None}
        self.steps.append(step)
        self.calls[call_id] = step

    def record_response_item(self, item):
        # A single model call can run JavaScript and dispatch several native
        # operations. Keep both the model's code/output and the actual operations.
        kind = item["type"]
        call_id = item.get("call_id")
        if kind in ("custom_tool_call", "function_call"):
            self.answer_text = None
            inputs = item.get("input", item.get("arguments"))
            if kind == "function_call":
                try:
                    inputs = json.loads(inputs)
                except (TypeError, ValueError):
                    pass
            if call_id not in self.calls:
                self.add_call(call_id, item["name"], inputs)
        elif kind in ("custom_tool_call_output", "function_call_output") and call_id in self.calls:
            output = item["output"]
            if isinstance(output, list):
                output = "\n".join(block.get("text", "[image]" if block["type"] == "input_image"
                                             else f"[{block['type']}]") for block in output)
            step = self.calls[call_id]
            step["result"] = output
            if step["is_error"] is None:
                step["is_error"] = item.get("status") == "failed" or output.startswith("Script failed")

    def record_item(self, item, completed):
        kind = item["type"]
        if kind in ("agentMessage", "reasoning", "plan"):
            if completed:
                text = item.get("text") or "\n".join(item.get("summary", []) + item.get("content", []))
                if text:
                    self.steps.append({"type": "thinking" if kind == "reasoning" else "text", "text": text})
                if kind == "agentMessage" and item.get("phase") in (None, "final_answer"):
                    self.answer_text = text
            return
        if kind in ("userMessage", "functionCallOutput", "contextCompaction"):
            return
        call_id = item["id"]
        if call_id not in self.calls:
            if kind == "commandExecution":
                inputs = {"command": item["command"], "cwd": item["cwd"]}
            elif kind == "imageView":
                inputs = {"path": item["path"]}
            else:
                inputs = {k: v for k, v in item.items() if k not in ("type", "id", "status")}
            self.add_call(call_id, kind, inputs)
        step = self.calls[call_id]
        for field in ("startedAtMs", "completedAtMs", "durationMs", "exitCode", "commandActions"):
            if item.get(field) is not None:
                step[field] = item[field]
        if completed:
            step = self.calls[call_id]
            step["is_error"] = item.get("status") in ("failed", "declined") or item.get("exitCode") not in (0, None)
            if kind == "commandExecution":
                step["result"] = item.get("aggregatedOutput") or step["result"] or ""
            elif kind == "imageView":
                step["result"] = "[image]"
            else:
                step["result"] = json.dumps(item, ensure_ascii=False)
            if item.get("status") == "declined":
                self.denials.append(call_id)

    def send(self, message):
        self.process.stdin.write((json.dumps(message) + "\n").encode())

    async def receive(self):
        line = await self.process.stdout.readline()
        if not line:
            self.exit_code = await self.process.wait()
            raise RuntimeError(f"Codex closed its event stream (exit {self.exit_code})")
        self.transcript.write(line)
        self.transcript.flush()
        event = json.loads(line)
        method = event.get("method")
        params = event.get("params", {})
        if method in ("item/started", "item/completed"):
            self.record_item(params["item"], method == "item/completed")
        elif method == "item/commandExecution/outputDelta":
            step = self.calls.get(params["itemId"])
            if step is not None:
                step["result"] = (step["result"] or "") + params["delta"]
        elif method == "rawResponseItem/completed":
            self.record_response_item(params["item"])
        elif method == "rawResponse/completed":
            if params.get("usage"):
                self.response_usage[params["responseId"]] = params["usage"]
            self.num_turns += 1
            if self.num_turns > self.max_turns or (self.num_turns == self.max_turns and not self.answer_text):
                raise RuntimeError(f"reached --max-turns {self.max_turns}")
        elif method == "model/rerouted":
            raise RuntimeError(f"Codex rerouted the model: {params}")
        elif method == "thread/tokenUsage/updated":
            self.token_usage = params["tokenUsage"]["total"]
        elif method == "turn/completed":
            self.answer_duration_ms = params["turn"].get("durationMs")
        elif method and "id" in event:
            raise RuntimeError(f"Codex requested unattended client interaction: {method}")
        return event

    async def request(self, method, params):
        self.request_id += 1
        self.send({"id": self.request_id, "method": method, "params": params})
        while True:
            event = await self.receive()
            if event.get("id") == self.request_id:
                if "error" in event:
                    raise RuntimeError(f"{method}: {event['error']['message']}")
                return event["result"]

    async def start_thread(self, workspace, args, private):
        await self.request("initialize", {"clientInfo": {"name": "kg_runner", "version": "1"},
                                           "capabilities": {"experimentalApi": True}})
        self.send({"method": "initialized"})
        thread = await self.request("thread/start", {
            "model": MODEL, "allowProviderModelFallback": False, "ephemeral": True,
            "cwd": str(workspace), "permissions": "kg", "approvalPolicy": "never",
            "developerInstructions": batch.system_append(args), "experimentalRawEvents": True,
        })
        self.session_id = thread["thread"]["id"]
        if (thread["model"] != MODEL or not thread["thread"]["ephemeral"] or thread["instructionSources"]
                or thread["approvalPolicy"] != "never" or (thread["activePermissionProfile"] or {}).get("id") != "kg"
                or thread["sandbox"].get("networkAccess") is not False):
            raise RuntimeError("Codex did not activate the requested clean, offline permission profile")
        servers = await self.request("mcpServerStatus/list", {"threadId": self.session_id})
        if servers["data"] or servers.get("nextCursor"):
            raise RuntimeError("Codex enabled an MCP server in the isolated thread")

        # Fail before sending the question if the effective OS sandbox is missing or too broad.
        canary = private / "private-probe"
        canary.touch()
        # The repo itself (the scripts, the original data folder, other graphs, the questions
        # with their gold answers, results and .env) must be unreadable: the session may see
        # only its copy of the data.
        hidden = [canary, *batch.probe_targets(args, Path(__file__))]
        auth = private / "codex/auth.json"
        if auth.exists():
            hidden.append(auth)
        probe = await self.request("command/exec", {
            "permissionProfile": "kg", "cwd": str(workspace),
            "command": ["python3", "-I", "-c", SANDBOX_PROBE, str(args.session_data),
                        *map(str, hidden)],
        })
        if probe["exitCode"] != 0:
            raise RuntimeError(f"data-only sandbox probe failed (exit {probe['exitCode']}): {probe['stderr']}")

    async def conversation(self, workspace, prompt, args, private):
        await self.start_thread(workspace, args, private)
        await self.request("turn/start", {"threadId": self.session_id,
                                          "input": [{"type": "text", "text": prompt}]})
        while True:
            event = await self.receive()
            if event.get("method") == "turn/completed":
                turn = event["params"]["turn"]
                if turn["status"] != "completed":
                    raise RuntimeError((turn.get("error") or {}).get("message") or turn["status"])
                if not self.answer_text:
                    raise RuntimeError("Codex completed without a final answer")
                return

    async def run(self, command, env, workspace, prompt, args, private, stderr, timeout):
        self.process = await asyncio.create_subprocess_exec(
            *command, cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=stderr, start_new_session=True,
            limit=64 * 1024 * 1024)
        try:
            await asyncio.wait_for(self.conversation(workspace, prompt, args, private), timeout)
            self.process.stdin.close()
            await asyncio.wait_for(self.process.wait(), 5)
            self.exit_code = self.process.returncode
            if self.exit_code:
                raise RuntimeError(f"Codex exited with code {self.exit_code}")
        finally:
            if self.process.returncode is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await self.process.communicate()


def run_question(question, folder, args, codex, workspace):
    if not workspace.exists():
        stage_dataset(args, workspace)
    # Invalidate the completion marker before replacing any artifacts on retry.
    (folder / "result.json").unlink(missing_ok=True)
    prompt = batch.write_prompt(question, folder, args)
    stderr_path = folder / "stderr.txt"
    start = time.monotonic()
    error = None
    with tempfile.TemporaryDirectory(dir=workspace.parent) as name, \
            (folder / "transcript.jsonl").open("wb") as transcript, stderr_path.open("wb") as stderr:
        private = Path(name)
        session = CodexSession(transcript, args.max_turns)
        command, env = session_command(codex, workspace, private)
        try:
            asyncio.run(session.run(command, env, workspace, prompt, args, private, stderr,
                                    args.timeout))
        except asyncio.TimeoutError:
            error = f"timed out after {args.timeout} seconds"
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            error = str(exc)
    if stderr_path.stat().st_size == 0:
        stderr_path.unlink()
    elif error:
        error += f" (see {stderr_path})"
    rates = None
    if args.input_usd_per_million is not None:
        rates = {"input": args.input_usd_per_million, "cached_input": args.cached_input_usd_per_million,
                 "output": args.output_usd_per_million}
    return batch.save_artifacts(
        question, folder, session.steps, session.answer_text, batch.parse_answer(session.answer_text),
        error, session.exit_code, session.session_id, MODEL, None, session.num_turns,
        round((time.monotonic() - start) * 1000), session.denials, metrics=session.metrics(rates))


def main():
    args = batch.parse_args(__doc__.splitlines()[0], codex_model=MODEL)
    codex = find_codex()
    if args.data.resolve() != args.data or args.data in args.questions.parents:
        sys.exit(f"Use a real {args.data} directory (no symlinks) and keep the question list outside it.")
    batch.prepare_output(args)
    # Lock the directory itself so two Codex batches cannot interleave traces.
    out_fd = os.open(args.out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(out_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"Another batch is using {args.out}.")
        with tempfile.TemporaryDirectory(prefix="kg-codex-") as name:
            workspace = Path(name).resolve() / "workspace"
            batch.run_batch(args, lambda q, f: run_question(q, f, args, codex, workspace),
                            expected_model=MODEL)
    finally:
        os.close(out_fd)


if __name__ == "__main__":
    main()
