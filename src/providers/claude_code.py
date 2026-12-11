"""Tool-free guessing through the installed, subscription-authenticated Claude Code CLI."""

import json
import os
import subprocess
import tempfile


class ClaudeCodeError(Exception):
    pass


class ClaudeCodeTimeout(ClaudeCodeError):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"Claude Code timed out after {seconds}s.")


def run_cli(options, *, prompt=None, timeout):
    # Keep the user's normal Claude login. API keys, provider overrides, editor
    # integration and the benchmark's current working directory are not inherited.
    keys = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "XDG_CONFIG_HOME",
            "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    command = ["claude", "--safe-mode", "--setting-sources", "", *options]
    try:
        with tempfile.TemporaryDirectory(prefix="twenty-q-") as directory:
            return subprocess.run(command, cwd=directory, env=env, input=prompt or "",
                                  text=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise ClaudeCodeError("Claude Code is required. Install the claude CLI and sign in.") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClaudeCodeTimeout(timeout) from exc
    except OSError as exc:
        raise ClaudeCodeError(f"Could not start Claude Code: {exc}") from exc


def check_subscription():
    proc = run_cli(["auth", "status", "--json"], timeout=30)
    try:
        status = json.loads(proc.stdout)
    except ValueError:
        status = {}
    if (proc.returncode or not isinstance(status, dict) or status.get("loggedIn") is not True
            or status.get("apiProvider") != "firstParty"
            or status.get("authMethod") not in ("claude.ai", "oauth_token")):
        raise ClaudeCodeError("Claude subscription login required. Run: claude auth login --claudeai")


def guess(model, effort, messages, timeout):
    history = messages[1:]
    # A print invocation takes one user input. Supply the entire visible history
    # explicitly so replay after an interruption requires no Claude session.
    prompt = history[0]["content"] if len(history) == 1 else (
        "Continue this 20 Q game. The visible conversation in chronological order is:\n"
        + json.dumps(history, ensure_ascii=False))
    options = ["--print", "--model", model, "--effort", effort, "--system-prompt", messages[0]["content"],
               "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--settings", '{"disableAllHooks":true,"disableClaudeAiConnectors":true}',
               "--disable-slash-commands", "--permission-mode", "dontAsk", "--permission-prompts", "none",
               "--no-session-persistence", "--max-turns", "1", "--verbose", "--output-format", "stream-json"]
    proc = run_cli(options, prompt=prompt, timeout=timeout)
    try:
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        if any(not isinstance(event, dict) for event in events):
            raise ValueError()
    except ValueError as exc:
        raise ClaudeCodeError("Claude Code returned an invalid event stream.") from exc
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    if proc.returncode or result.get("is_error") or result.get("subtype") != "success":
        detail = result.get("result") or result.get("errors") or proc.stderr.strip() or "missing success result"
        raise ClaudeCodeError(f"Claude Code stopped: {str(detail)[:500]}")
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    if (init.get("model") != model or init.get("tools") != [] or init.get("mcp_servers") != []
            or init.get("apiKeySource") != "none"):
        raise ClaudeCodeError("Claude Code did not confirm the requested model, empty tools/MCP and key-free auth.")
    replies = [e.get("message", {}) for e in events if e.get("type") == "assistant"]
    if not replies or any(m.get("model") != model for m in replies):
        raise ClaudeCodeError("The Claude response did not confirm the pinned model.")
    if (result.get("permission_denials") or any(
            block.get("type") not in ("text", "thinking", "redacted_thinking")
            for message in replies for block in message.get("content", []))):
        raise ClaudeCodeError("Claude Code reported a tool action during a tool-free turn.")
    text = result.get("result")
    if not isinstance(text, str) or not text.strip():
        raise ClaudeCodeError("Claude Code returned no visible answer.")
    return {"text": text.strip(), "model": model, "usage": result.get("usage", {})}
