"""Headless Gemini 4 Neon guessing through the locally signed-in Antigravity CLI."""

import json
import os
import signal
import threading
from pathlib import Path
import subprocess
import tempfile

from antigravity_trace import TraceError, verified_tools


MODEL = "gemini-4-neon-xhigh"
DISPLAY_MODEL = "Gemini 4 Neon (XHigh)"
AGENT = "twenty-q-guesser"
# Google always includes send_message. Keep the explicit allowlist nonempty
# and reject even that tool if the stream records an invocation.
AGENT_HEADER = """---
name: twenty-q-guesser
description: Play the guessing role in 20 Q.
mainAgent: true
subagent: false
tools: [send_message]
commandExecutionPolicy: "off"
inheritMcp: false
inheritCustomizations: false
---
"""
SETTINGS = {
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "permissions": {"deny": [f"{action}(*)" for action in
        ("read_file", "write_file", "read_url", "execute_url", "download_url", "command", "mcp")]},
}


class AntigravityError(Exception):
    pass


class AntigravityTurnTimeout(AntigravityError):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"Antigravity timed out after {seconds}s.")


class MissingSessionMetadata(AntigravityError):
    """A new stream started without the init required to verify the session."""


def cli_env():
    # agy uses the local Google login. Do not inherit API key, project, model,
    # alternate provider, IDE integration or repository environment variables.
    keys = ("HOME", "PATH", "USER", "LANG", "LC_ALL", "TMPDIR", "XDG_CONFIG_HOME",
            "SSL_CERT_FILE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
    return {key: os.environ[key] for key in keys if key in os.environ}


def run_cli(options, directory, timeout):
    try:
        proc = subprocess.run(["agy", "--log-file", os.devnull, *options], cwd=directory, env=cli_env(),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        raise AntigravityError(f"Could not start the Antigravity CLI (agy): {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AntigravityError(f"Antigravity timed out after {timeout}s.") from exc
    if proc.returncode:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise AntigravityError(f"Antigravity exited {proc.returncode}: {detail[-500:]}")
    return proc


def check_cli():
    with tempfile.TemporaryDirectory(prefix="twenty-q-") as directory:
        run_cli(["models"], directory, 30)


def guess(model, effort, messages, timeout):
    history = messages[1:]
    prompt = history[0]["content"] if len(history) == 1 else (
        "Continue this 20 Q game. The visible conversation in chronological order is:\n"
        + json.dumps(history, ensure_ascii=False))
    with tempfile.TemporaryDirectory(prefix="twenty-q-") as directory:
        agent_file = Path(directory) / ".agents" / "agents" / AGENT / "agent.md"
        agent_file.parent.mkdir(parents=True)
        agent_file.write_text(AGENT_HEADER + messages[0]["content"] + "\n", encoding="utf-8")
        options = ["--agent", AGENT, "--model", model, "--effort", effort, "--sandbox",
                   "--settings", json.dumps(SETTINGS), "--disable-slash-commands",
                   "--output-format", "stream-json", "-p", prompt]
        return run_turn(options, directory, model, timeout)


def run_turn(options, directory, model, timeout):
    """Validate stdout as events arrive. A rejected init stops the child immediately."""
    command = ["agy", "--log-file", os.devnull, *options]
    with tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.Popen(command, cwd=directory, env=cli_env(), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=stderr, text=True, start_new_session=True)
        except OSError as exc:
            raise AntigravityError(f"Could not start the Antigravity CLI (agy): {exc}") from exc

        def stop():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        expired = threading.Event()

        def deadline():
            expired.set()
            stop()

        timer = threading.Timer(timeout, deadline)
        timer.daemon = True
        timer.start()
        try:
            reply = read_reply(proc.stdout, directory, model)
            exit_code = proc.wait()
            timer.cancel()
            timer.join()
            if expired.is_set():
                raise AntigravityTurnTimeout(timeout)
            if exit_code != 0 or reply is None:
                stderr.seek(0, os.SEEK_END)
                stderr.seek(max(0, stderr.tell() - 500))
                detail = stderr.read().decode(errors="replace").strip()
                raise AntigravityError(f"Antigravity returned no successful turn (exit {proc.returncode}). {detail}")
            stderr.seek(0)
            if any(marker in line.lower() for line in stderr for marker in
                   (b"falling back", b"fallback", b"soft-denied")):
                raise AntigravityError("Antigravity reported a fallback or denied tool call.")
            try:
                reply["available_tools"] = verified_tools(reply["conversation_id"], model, DISPLAY_MODEL)
            except TraceError as exc:
                raise AntigravityError(str(exc)) from exc
            return reply
        finally:
            timer.cancel()
            if proc.poll() is None:
                stop()
            proc.stdout.close()
            proc.wait()


def check_init(init, directory, model):
    # The native session also uses this display label for the pinned model.
    if init.get("model") not in (model, DISPLAY_MODEL):
        raise AntigravityError(f"Antigravity reported model {init.get('model')!r}; requested {model!r}.")
    if init.get("agent") != AGENT:
        raise AntigravityError(f"Antigravity reported agent {init.get('agent')!r}; requested {AGENT!r}.")
    if not isinstance(init.get("cwd"), str) or Path(init["cwd"]).resolve() != Path(directory).resolve():
        raise AntigravityError("Antigravity reported a different workspace than the isolated game directory.")
    # The CLI reports its whole registry here, even for a restricted agent.
    # The model-facing inventory is checked after the CLI flushes the request.
    tools = init.get("tools")
    if not isinstance(tools, list) or not all(isinstance(name, str) for name in tools):
        raise AntigravityError("Antigravity did not report a valid CLI tool registry.")
    if init.get("permission_mode") not in ("strict", "request-review"):
        raise AntigravityError(f"Antigravity reported unexpected permission mode {init.get('permission_mode')!r}.")


def read_reply(lines, directory, model):
    init = result = None
    conversation_id = None
    saw_answer = False
    user_step = None
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise AntigravityError("Antigravity returned an invalid event stream.") from exc
        name = event.get("event") if isinstance(event, dict) else None
        data = event.get(name) if isinstance(name, str) else None
        if not isinstance(data, dict) or result is not None:
            raise AntigravityError("Antigravity returned unexpected turn metadata.")
        if name == "step_update":
            kind = data.get("step_type")
            if (kind not in ("user_input", "agent_response", "planner_response", "checkpoint", "thinking")
                    or any(data.get(k) for k in ("tool_name", "tool_info", "subagent_info"))):
                raise AntigravityError(f"Antigravity reported a tool, subagent or unexpected step ({kind!r}).")
            if data.get("model", model) not in (model, DISPLAY_MODEL):
                raise AntigravityError("Antigravity reported a different model during the turn.")
        if init is None:
            if name != "init":
                detail = str(data.get("error") or data.get("status") or "")[:200] if name == "result" else ""
                raise MissingSessionMetadata(
                    f"Antigravity started without session metadata (first event {name!r})." + (f" {detail}" if detail else ""))
            check_init(data, directory, model)
            conversation_id = event.get("conversation_id") or data.get("conversation_id")
            if not isinstance(conversation_id, str) or not conversation_id:
                raise AntigravityError("Antigravity did not identify the new conversation.")
            init = data
        elif name == "step_update":
            if data.get("conversation_id", conversation_id) != conversation_id:
                raise AntigravityError("Antigravity reported a step from another conversation.")
            if kind == "user_input":
                index = data.get("step_index")
                if saw_answer or (user_step is not None and index != user_step):
                    raise AntigravityError("Antigravity injected another user message during the turn.")
                user_step = index
            saw_answer |= kind in ("agent_response", "planner_response")
        elif name == "result":
            result = data
        else:
            raise AntigravityError(f"Antigravity returned unexpected event {name!r}.")
    if result is None:
        return None
    if result.get("status") != "SUCCESS":
        raise AntigravityError(f"Antigravity stopped: {str(result.get('error') or result.get('status'))[:500]}")
    text = result.get("response")
    if (not saw_answer or result.get("num_turns") != 1
            or result.get("model", model) not in (model, DISPLAY_MODEL)
            or result.get("conversation_id") != conversation_id
            or not isinstance(text, str) or not text.strip()):
        raise AntigravityError("Antigravity did not confirm one fresh turn with a visible reply.")
    return {"text": text.strip(), "model": model, "reported_model": init["model"],
            "usage": result.get("usage", {}), "agent": init["agent"], "conversation_id": conversation_id,
            "registered_tool_count": len(init["tools"]),
            "tool_calls": 0}
