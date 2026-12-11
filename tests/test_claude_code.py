import json
import csv
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bench
import claude_code


MODEL = "claude-opus-5-5"
QUESTION = '{"action":{"question":"Is it a place?"}}'
MESSAGES = [{"role": "system", "content": "Rules"},
            {"role": "user", "content": "Opening"}]


def stream(tools=(), actual_model=MODEL, block=None, text=QUESTION):
    events = [
        {"type": "system", "subtype": "init", "model": MODEL, "tools": list(tools),
         "mcp_servers": [], "apiKeySource": "none"},
        {"type": "assistant", "message": {"model": actual_model, "content": [
            block or {"type": "text", "text": text}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": text},
    ]
    return subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)), "")


class ClaudeTests(unittest.TestCase):
    def test_real_cli_arguments_isolation_and_history(self):
        history = MESSAGES + [{"role": "assistant", "content": QUESTION}, {"role": "user", "content": "yes"}]
        def run(cmd, **kw):
            self.assertEqual(list(Path(kw["cwd"]).iterdir()), [])
            self.assertNotIn(bench.ROOT, Path(kw["cwd"]).parents)
            for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK"):
                self.assertNotIn(key, kw["env"])
            self.assertEqual(cmd[cmd.index("--tools") + 1], "")
            self.assertEqual(cmd[cmd.index("--effort") + 1], "xhigh")
            self.assertEqual(cmd[cmd.index("--system-prompt") + 1], "Rules")
            for flag in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
                self.assertIn(flag, cmd)
            if kw["input"] != "Opening":
                self.assertEqual(json.loads(kw["input"].split("\n", 1)[1]), history[1:])
            return stream()
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy", "CLAUDE_CODE_USE_BEDROCK": "1"}), \
                patch("claude_code.subprocess.run", side_effect=run):
            for messages in (MESSAGES, history):
                self.assertEqual(claude_code.guess(MODEL, "xhigh", messages, 100)["text"], QUESTION)

    def test_forbidden_tools_and_model_fallback(self):
        for response in (stream(tools=["Read"]), stream(actual_model="other"),
                         stream(block={"type": "tool_use", "name": "Bash"})):
            with patch("claude_code.run_cli", return_value=response), self.assertRaises(claude_code.ClaudeCodeError):
                claude_code.guess(MODEL, "xhigh", MESSAGES, 10)

    def test_auth_billing_route(self):
        for method in ("claude.ai", "api_key", "none"):
            data = {"loggedIn": True, "authMethod": method, "apiProvider": "firstParty"}
            with patch("claude_code.run_cli", return_value=subprocess.CompletedProcess([], 0, json.dumps(data), "")):
                if method == "claude.ai":
                    claude_code.check_subscription()
                else:
                    with self.assertRaises(claude_code.ClaudeCodeError):
                        claude_code.check_subscription()

    def test_replays_guesser_without_a_second_call(self):
        model = bench.ClaudeCodeGuesser(MODEL, "xhigh", 20)
        ctx = dict(game_id="game", turn=1, role="guesser")
        with tempfile.TemporaryDirectory() as tmp, patch("claude_code.run_cli", return_value=stream()) as cli:
            model.audit_path = Path(tmp) / "calls.jsonl"
            self.assertEqual(model.complete(MESSAGES, ctx), QUESTION)
            record = json.loads(model.audit_path.read_text())
            model.saved_calls = {("game", 1, "guesser"): record}
            self.assertEqual(model.complete(MESSAGES, ctx), QUESTION)
            with self.assertRaises(bench.ResumeMismatch):
                model.complete(MESSAGES[:-1], ctx)
            self.assertEqual(cli.call_count, 1)

    def test_subscription_pair(self):
        args = bench.parser().parse_args(["--claude-plan"])
        plan = bench.make_plan(args)
        with patch("claude_code.check_subscription"), patch("bench.PlanSession"):
            guesser, answerer = bench.create_backends(args, plan["models"])[MODEL]
        self.assertIsInstance(guesser, bench.ClaudeCodeGuesser)
        self.assertEqual((guesser.effort, answerer.model, answerer.effort), ("xhigh", "gpt-6.2-astra", "low"))
        self.assertIsNotNone(answerer.plan_session)

    def test_900_second_deadline_scores_loss_and_plays_next_game(self):
        moves = [stream(text='{"action":{"guess":"incorrect"}}'), subprocess.TimeoutExpired("claude", 900),
                 stream(text='{"action":{"guess":"Fergana Valley"}}')]
        with (tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO),
              patch("claude_code.check_subscription"), patch("bench.PlanSession"),
              patch("claude_code.subprocess.run", side_effect=moves) as cli):
            out = Path(tmp) / "run"
            args = bench.parser().parse_args(["--claude-plan", "--guesser-timeout", "900", "--limit", "2",
                                              "--output", str(out)])
            self.assertEqual(bench.run(args), 0)
            loss, win = bench.read_records(out / "games.jsonl")
            self.assertEqual((loss["status"], loss["loss_reason"], loss["timeout_turn"]), ("lost", "guesser_timeout", 2))
            self.assertEqual((loss["turns_used"], len(loss["turns"]), loss["false_guesses"]), (50, 1, 1))
            self.assertEqual((loss["questions_asked"], loss["unknown_replies"], win["status"]), (0, 0, "won"))
            summary, = json.loads((out / "summary.json").read_text())
            self.assertEqual((summary["scored_games"], summary["wins"], summary["timeout_losses"], summary["errors"]),
                             (2, 1, 1, 0))
            with (out / "target-timing.csv").open() as f:
                loss_time, win_time = csv.DictReader(f)
            self.assertEqual((loss_time["guesser_turns"], loss_time["scored_turns"]), ("2", "50"))
            self.assertGreaterEqual(float(loss_time["guesser_seconds"]), 900)
            self.assertEqual(win_time["guesser_turns"], "1")
            timing = (out / "target-timing.csv").read_bytes()
            self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
            self.assertEqual(cli.call_count, 3)
            self.assertEqual((out / "target-timing.csv").read_bytes(), timing)

    def test_resume_after_legacy_or_uncheckpointed_timeout(self):
        for saved_game in (True, False):
            with (self.subTest(saved_game=saved_game), tempfile.TemporaryDirectory() as tmp,
                  patch("sys.stdout", new_callable=io.StringIO) as stdout,
                  patch("claude_code.check_subscription"), patch("bench.PlanSession")):
                out = Path(tmp) / "run"
                args = bench.parser().parse_args(["--claude-plan", "--guesser-timeout", "900", "--limit", "2",
                                                  "--output", str(out)])
                # The previous adapter surfaced an untyped error on this local deadline.
                old_error = claude_code.ClaudeCodeError("Claude Code timed out after 900s.")
                with patch("claude_code.guess", side_effect=old_error):
                    self.assertEqual(bench.run(args), 1)
                audit = (out / "calls.jsonl").read_bytes()
                if saved_game:
                    snapshot = (out / "games.jsonl").read_bytes()
                    stdout.seek(0)
                    stdout.truncate()
                    self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out), "--dry-run"])), 0)
                    self.assertEqual(json.loads(stdout.getvalue())["completed_games"], 1)
                    self.assertEqual((out / "games.jsonl").read_bytes(), snapshot)
                else:
                    (out / "games.jsonl").unlink()
                with patch("claude_code.subprocess.run", return_value=stream(text='{"action":{"guess":"Fergana Valley"}}')) as cli:
                    self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
                    self.assertEqual(cli.call_count, 1)
                loss, win = bench.read_records(out / "games.jsonl")
                self.assertEqual((loss["status"], loss["timeout_turn"], win["status"]), ("lost", 1, "won"))
                self.assertTrue((out / "calls.jsonl").read_bytes().startswith(audit))

    def test_shorter_deadline_and_claude_provider_error_still_stop(self):
        for failure in (claude_code.ClaudeCodeTimeout(360), claude_code.ClaudeCodeError("Claude Code stopped: quota")):
            with (tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO),
                  patch("claude_code.check_subscription"), patch("bench.PlanSession"),
                  patch("claude_code.guess", side_effect=failure) as cli):
                out = Path(tmp) / "run"
                seconds = getattr(failure, "seconds", 900)
                args = bench.parser().parse_args(["--claude-plan", "--guesser-timeout", str(seconds),
                                                  "--limit", "2", "--output", str(out)])
                self.assertEqual(bench.run(args), 1)
                game, = bench.read_records(out / "games.jsonl")
                self.assertEqual(game["status"], "error")
                self.assertEqual(cli.call_count, 1)
