import copy
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import antigravity_cli as antigravity
import antigravity_trace
import bench
from rescore import rescore


ACTION = {"action": {"question": "Is it a place?"}}
SESSION = "0cf15567-4aeb-4f31-a693-9827684fe2fc"


def events(directory):
    return [
        {"event": "init", "conversation_id": SESSION, "init": {"model": antigravity.MODEL, "agent": antigravity.AGENT,
         "cwd": str(directory), "tools": ["run_command", "view_file", "browser_get_dom", "send_message"],
         "permission_mode": "strict"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response"}},
        {"event": "result", "result": {"num_turns": 1, "status": "SUCCESS", "conversation_id": SESSION,
         "response": json.dumps(ACTION)}},
    ]


def read(stream, directory):
    return antigravity.read_reply(map(json.dumps, stream), directory, antigravity.MODEL)


def generation(names):
    def varint(number):
        result = bytearray()
        while number >= 128:
            result.append(128 | (number & 127))
            number >>= 7
        return bytes(result) + bytes([number])
    def field(key, value):
        return varint(key * 8 + 2) + varint(len(value)) + value
    schema = b'{"type":"object","properties":{}}'
    declarations = b"".join(field(8, field(1, name.encode()) + field(2, b"description") + field(3, schema))
                            for name in names)
    return (field(1, field(21, antigravity.DISPLAY_MODEL.encode()) + declarations) +
            field(3, field(28, antigravity.MODEL.encode())))


class AntigravityTests(unittest.TestCase):
    def test_resume_short_timeout_then_score_long_timeout_once(self):
        with (tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO),
              patch.object(antigravity, "check_cli"), patch("bench.PlanSession")):
            out = Path(tmp) / "run"
            args = bench.parser().parse_args(["--agy-plan", "--limit", "2", "--questions", "2",
                                              "--timeout", "360", "--output", str(out)])
            wrong = {"text": '{"action":{"guess":"wrong"}}'}
            short_timeout = antigravity.AntigravityError("Antigravity timed out after 360s.")
            with (patch.object(bench.AntigravityGuesser, "terminal_error", bench.BenchError),
                  patch.object(antigravity, "guess", side_effect=[wrong, short_timeout])):
                self.assertEqual(bench.run(args), 1)
            # Reproduce the original Neon config which predates role-specific timeouts.
            config = out / "config.json"
            plan = json.loads(config.read_text())
            del plan["settings"]["guesser_timeout"]
            config.write_text(json.dumps(plan))
            original = config.read_bytes()
            resume = bench.parser().parse_args(["--resume", str(out)])
            win = {"text": '{"action":{"guess":"Fergana Valley"}}'}
            with patch.object(antigravity, "guess", side_effect=[antigravity.AntigravityTurnTimeout(900), win]) as cli:
                self.assertEqual(bench.run(resume), 0)
                self.assertEqual([call.args[-1] for call in cli.call_args_list], [900, 900])
                first_messages = cli.call_args_list[0].args[2]
                self.assertIn("Current turn: 2 of 2", first_messages[0]["content"])
                self.assertEqual(first_messages[-1]["content"], "no")
                self.assertEqual(bench.run(resume), 0)
                self.assertEqual(cli.call_count, 2)
            loss, next_game = bench.read_records(out / "games.jsonl")
            self.assertEqual((loss["status"], loss["timeout_turn"], loss["timeout_seconds"]), ("lost", 2, 900))
            self.assertEqual((loss["turns_used"], len(loss["turns"]), loss["false_guesses"]), (2, 1, 1))
            self.assertEqual(next_game["status"], "won")
            summary, = json.loads((out / "summary.json").read_text())
            self.assertEqual((summary["scored_games"], summary["timeout_losses"], summary["errors"]), (2, 1, 0))
            self.assertEqual(config.read_bytes(), original)
            calls = list(bench.read_records(out / "calls.jsonl"))
            self.assertFalse(bench.is_scored_timeout_call(calls[1]))
            self.assertTrue(bench.is_scored_timeout_call(calls[2]))
            self.assertFalse(bench.is_scored_timeout_call(dict(calls[2], role="answerer")))

    def test_resume_retries_missing_init_on_the_same_turn(self):
        oracle = {"status": "completed", "output": [{"type": "message", "role": "assistant",
                  "content": [{"type": "output_text", "text": '{"answer":"yes"}'}]}]}
        attempts = []
        def cli(options, directory, model, timeout):
            attempts.append((directory, options[options.index("-p") + 1]))
            stream = events(directory)
            if len(attempts) == 2:
                raise antigravity.AntigravityError("Antigravity started without session metadata.")  # Older runner
            if len(attempts) == 3:
                return read(stream[1:], directory)
            if len(attempts) > 3:
                answer = "Samarkand" if len(attempts) == 4 else "Fergana Valley"
                stream[-1]["result"]["response"] = json.dumps({"action": {"guess": answer}})
            return read(stream, directory)

        with (tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO),
              patch.object(antigravity, "check_cli"), patch.object(antigravity, "run_turn", side_effect=cli),
              patch("bench.urllib.request.build_opener"), patch("bench.PlanSession") as session,
              patch("bench.read_stream", return_value=oracle) as answerer, patch("bench.time.sleep") as sleep):
            session.return_value.access_token.return_value = "test"
            out = Path(tmp) / "run"
            args = bench.parser().parse_args(["--agy-plan", "--limit", "2", "--output", str(out)])
            with patch.object(bench.AntigravityGuesser, "terminal_error", bench.BenchError):
                self.assertEqual(bench.run(args), 1)  # Old resumable checkpoint
            self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
            first, second = bench.read_records(out / "games.jsonl")
            self.assertEqual([first["status"], second["status"]], ["won", "won"])
            self.assertEqual((first["turns_used"], first["questions_asked"], first["unknown_replies"]), (2, 1, 0))
            self.assertEqual(answerer.call_count, 1)
            self.assertEqual(len({d for d, _ in attempts}), 5)
            self.assertEqual(len({p for _, p in attempts[1:4]}), 1)
            sleep.assert_called_once_with(5)
            records = list(bench.read_records(out / "calls.jsonl"))
            retry, success = records[3:5]
            self.assertIn("without session metadata", retry["error"])
            self.assertEqual([r["attempt"] for r in (retry, success)], [1, 2])
            self.assertEqual(retry["request"], success["request"])

    def test_startup_retries_are_bounded_and_reject_unverified_moves(self):
        good = events("/tmp")
        early_tool = {"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "send_message"}}
        bad_model = copy.deepcopy(good)
        bad_model[0]["init"]["model"] = "other"
        for stream, expected_calls in [([good[-1]], 5), ([early_tool], 1), (bad_model, 1)]:
            with (self.subTest(stream=stream), tempfile.TemporaryDirectory() as tmp,
                  patch("sys.stdout", new_callable=io.StringIO), patch("bench.time.sleep") as sleep):
                model = bench.AntigravityGuesser(antigravity.MODEL, "xhigh", 360)
                model.audit_path = Path(tmp) / "calls.jsonl"
                with patch.object(model, "guess", side_effect=lambda _: read(stream, "/tmp")) as cli:
                    game = bench.play_game(model, bench.DemoModel(), bench.Target("elephant", ()), 50, "id")
                self.assertEqual((game["status"], game["turns_used"], game["failed_turn"]), ("lost", 50, 1))
                self.assertEqual(game["turns"], [])
                self.assertEqual(cli.call_count, expected_calls)
                self.assertEqual(sleep.call_count, expected_calls - 1)
                self.assertTrue(all("error" in r and "response" not in r for r in bench.read_records(model.audit_path)))

    def test_exhausted_retries_advance_and_resume_without_retrying_failed_game(self):
        for failed_turn, saved_game in ((48, True), (49, False)):
            with (self.subTest(failed_turn=failed_turn), tempfile.TemporaryDirectory() as tmp,
                  patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO),
                  patch.object(antigravity, "check_cli"), patch("bench.PlanSession"), patch("bench.time.sleep")):
                out = Path(tmp) / "run"
                args = bench.parser().parse_args(["--agy-plan", "--limit", "2", "--output", str(out)])
                wrong = {"text": '{"action":{"guess":"wrong"}}'}
                failure = antigravity.MissingSessionMetadata("missing init")
                moves = [wrong] * (failed_turn - 1) + [failure] * 5 + [KeyboardInterrupt()]
                with patch.object(antigravity, "guess", side_effect=moves) as cli:
                    self.assertEqual(bench.run(args), 130)  # Interrupted during the next target.
                    self.assertEqual(cli.call_count, len(moves))
                loss, = bench.read_records(out / "games.jsonl")
                self.assertEqual((loss["status"], loss["failed_turn"], loss["error"]), ("lost", failed_turn, "missing init"))
                self.assertEqual((loss["false_guesses"], loss["turns_used"]), (failed_turn - 1, 50))
                if not saved_game:
                    (out / "games.jsonl").unlink()  # Only the audit made it to disk.
                resume = bench.parser().parse_args(["--resume", str(out)])
                win = {"text": '{"action":{"guess":"Fergana Valley"}}'}
                with patch.object(antigravity, "guess", return_value=win) as cli:
                    self.assertEqual(bench.run(resume), 0)
                    self.assertEqual(bench.run(resume), 0)
                    cli.assert_called_once()
                first, second = bench.read_records(out / "games.jsonl")
                self.assertEqual(first["turns"], loss["turns"])
                self.assertEqual((first["status"], first["loss_reason"], second["status"]), ("lost", "guesser_error", "won"))
                summary, = json.loads((out / "summary.json").read_text())
                self.assertEqual((summary["games"], summary["scored_games"], summary["wins"], summary["errors"]),
                                 (2, 2, 1, 0))
                self.assertEqual(summary["guesser_error_losses"], 1)
                self.assertEqual(rescore([first, second])[antigravity.MODEL]["turns"], 51)

    def test_previously_skipped_game_scores_on_resume_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO):
            out = Path(tmp)
            args = bench.parser().parse_args(["--agy-plan", "--limit", "1"])
            plan = bench.make_plan(args)
            (out / "config.json").write_text(json.dumps(plan))
            model = antigravity.MODEL
            saved = dict(game_id=f"{model}/r1/row1", guesser_model=model, target="Samarkand", aliases=[],
                         status="skipped", won=False, turns_used=0, failed_turn=1, error="missing init", turns=[])
            bench.save_games(out, [saved])
            self.assertEqual(rescore([saved], turn_budget=50)[model]["turns"], 50)
            self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out), "--dry-run"])), 0)
            self.assertEqual(list(bench.read_records(out / "games.jsonl")), [saved])
            with patch("bench.create_backends", side_effect=AssertionError("No live calls needed")):
                self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
            game, = bench.read_records(out / "games.jsonl")
            self.assertEqual((game["status"], game["turns_used"], game["error"]), ("lost", 50, "missing init"))
            legacy_call = {"api": "antigravity", "role": "guesser", "turn": 1, "game_status": "skipped",
                           "model": model, "request": {}, "error": "missing init"}
            with self.assertRaises(bench.GuesserErrorLoss):
                bench.saved_response({(saved["game_id"], 1, "guesser"): legacy_call},
                                     dict(legacy_call, game_id=saved["game_id"]), model, {})

    def test_resume_old_terminal_neon_error_without_another_guess(self):
        with (tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO),
              patch.object(antigravity, "check_cli"), patch("bench.PlanSession")):
            out = Path(tmp) / "run"
            args = bench.parser().parse_args(["--agy-plan", "--guesser-timeout", "900", "--limit", "1",
                                              "--output", str(out)])
            with (patch.object(bench.AntigravityGuesser, "terminal_error", bench.BenchError),
                  patch.object(antigravity, "guess", side_effect=antigravity.AntigravityError("invalid event stream"))):
                self.assertEqual(bench.run(args), 1)
            with patch("bench.create_backends", side_effect=AssertionError("No live calls needed")):
                self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
            game, = bench.read_records(out / "games.jsonl")
            self.assertEqual((game["loss_reason"], game["turns_used"], game["failed_turn"]), ("guesser_error", 50, 1))

    def test_guesser_isolation_history_and_resume(self):
        args = bench.parser().parse_args(["--agy-plan"])
        plan = bench.make_plan(args)
        self.assertEqual((plan["models"], plan["total_games"]), ([antigravity.MODEL], 100))
        with patch.object(antigravity, "check_cli"), patch("bench.PlanSession"):
            guesser, answerer = bench.create_backends(args, plan["models"])[antigravity.MODEL]
        self.assertEqual((answerer.model, answerer.effort), ("gpt-6.2-astra", "low"))
        self.assertIsNotNone(answerer.plan_session)
        messages = [{"role": "system", "content": "rules for this turn"},
                    {"role": "user", "content": bench.opening(50)}]
        workspaces = []

        def cli(cmd, directory, model, timeout):
            work = Path(directory)
            self.assertNotIn(bench.ROOT, work.parents)
            self.assertEqual([p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()],
                             [".agents/agents/twenty-q-guesser/agent.md"])
            config = (work / ".agents/agents/twenty-q-guesser/agent.md").read_text()
            for rule in ("rules for this turn", "tools: [send_message]", "inheritMcp: false", "inheritCustomizations: false"):
                self.assertIn(rule, config)
            options = dict((flag, cmd[cmd.index(flag) + 1]) for flag in
                           ("--agent", "--model", "--effort", "--settings", "-p"))
            self.assertEqual((options["--model"], options["--effort"]), (antigravity.MODEL, "xhigh"))
            self.assertNotIn("--json-schema", cmd)
            self.assertIn("read_file(*)", json.loads(options["--settings"])["permissions"]["deny"])
            self.assertNotIn("GEMINI_API_KEY", antigravity.cli_env())
            if workspaces:
                self.assertEqual(json.loads(options["-p"].split("\n", 1)[1]), messages[1:])
            else:
                self.assertEqual(options["-p"], bench.opening(50))
            workspaces.append(work)
            return read(events(work), work)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GEMINI_API_KEY": "dummy"}), \
                patch.object(antigravity, "run_turn", side_effect=cli):
            guesser.audit_path = Path(tmp) / "calls.jsonl"
            ctx = dict(game_id="game", turn=1, role="guesser")
            self.assertEqual(json.loads(guesser.complete(messages, ctx)), ACTION)
            messages += [{"role": "assistant", "content": json.dumps(ACTION)}, {"role": "user", "content": "no"}]
            ctx["turn"] = 2
            guesser.complete(messages, ctx)
            record = json.loads(guesser.audit_path.read_text().splitlines()[-1])
            guesser.saved_calls = {("game", 2, "guesser"): record}
            guesser.complete(messages, ctx)
            self.assertEqual(len(set(workspaces)), 2)
            self.assertTrue(all(not w.exists() for w in workspaces))
            self.assertEqual(record["response"]["tool_calls"], 0)

    def test_rejects_tool_access_model_fallback_and_stale_turn(self):
        good = events("/tmp")
        for n, field, changes in [
            (0, "init", {"model": "orchestrator"}), (0, "init", {"tools": None}),
            (0, "init", {"agent": "default"}), (0, "init", {"cwd": str(bench.ROOT)}),
            (0, "init", {"permission_mode": "always-proceed"}),
            (1, "step_update", {"step_type": "tool", "tool_name": "send_message"}),
            (1, "step_update", {"subagent_info": {"subagents": ["another agent"]}}),
            (2, "result", {"num_turns": 2}), (2, "result", {"model": "other"}),
            (2, "result", {"conversation_id": SESSION[::-1]}),
            (2, "result", {"status": "ERROR", "error": "quota exhausted"}),
        ]:
            with self.subTest(changes=changes):
                data = copy.deepcopy(good)
                data[n][field].update(changes)
                with self.assertRaises(antigravity.AntigravityError):
                    read(data, "/tmp")
        extra = {"event": "step_update", "step_update": {"step_type": "user_input", "step_index": 2}}
        with self.assertRaisesRegex(antigravity.AntigravityError, "injected"):
            read(good[:-1] + [extra, good[-1]], "/tmp")

    def test_live_stream_aborts_bad_init_before_model_wait_and_reports_cli_errors(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ, {"PATH": directory + os.pathsep + os.environ["PATH"], "HOME": directory}):
            executable = Path(directory) / "agy"
            def script(body):
                executable.write_text("#!" + sys.executable + "\nimport sys, time\n" + body)
                executable.chmod(0o700)
            stream = events(directory)
            trace = Path(directory) / ".gemini/antigravity-cli/conversations" / (SESSION + ".db")
            trace.parent.mkdir(parents=True)
            with sqlite3.connect(trace) as db:
                db.execute("CREATE TABLE trajectory_meta(cascade_id TEXT)")
                db.execute("CREATE TABLE gen_metadata(idx INTEGER PRIMARY KEY, data BLOB)")
                db.execute("INSERT INTO trajectory_meta VALUES (?)", (SESSION,))
                db.execute("INSERT INTO gen_metadata VALUES (0, ?)", (generation(["send_message", "manage_task"]),))
            def emit(data):
                return "print(" + repr(json.dumps(data)) + ", flush=True)\n"
            script("".join(map(emit, stream)))
            reply = antigravity.run_turn([], directory, antigravity.MODEL, 5)
            self.assertEqual(json.loads(reply["text"]), ACTION)
            self.assertEqual(reply["available_tools"], ["send_message", "manage_task"])
            self.assertEqual(reply["registered_tool_count"], 4)
            with sqlite3.connect(trace) as db:
                db.execute("UPDATE gen_metadata SET data = ?", (generation(["send_message", "view_file"]),))
            with self.assertRaisesRegex(antigravity.AntigravityError, "view_file"):
                antigravity.run_turn([], directory, antigravity.MODEL, 5)
            with sqlite3.connect(trace) as db:
                db.execute("INSERT INTO gen_metadata VALUES (1, ?)", (generation(["send_message"]),))
            with self.assertRaisesRegex(antigravity.AntigravityError, "multiple model invocations"):
                antigravity.run_turn([], directory, antigravity.MODEL, 5)
            script("print('quota exhausted', file=sys.stderr)\nsys.exit(1)\n")
            with self.assertRaisesRegex(antigravity.AntigravityError, "quota exhausted"):
                antigravity.run_turn([], directory, antigravity.MODEL, 5)
            script("".join(map(emit, stream)) + "print('falling back', file=sys.stderr)\n")
            with self.assertRaisesRegex(antigravity.AntigravityError, "fallback"):
                antigravity.run_turn([], directory, antigravity.MODEL, 5)
            script(emit(stream[0]) + "time.sleep(20)\n")
            with self.assertRaises(antigravity.AntigravityTurnTimeout) as deadline:
                antigravity.run_turn([], directory, antigravity.MODEL, 0.2)
            self.assertEqual(deadline.exception.seconds, 0.2)
            stream[0]["init"]["permission_mode"] = "always-proceed"
            script(emit(stream[0]) + "time.sleep(20)\n")
            start = time.monotonic()
            with self.assertRaisesRegex(antigravity.AntigravityError, "always-proceed"):
                antigravity.run_turn([], directory, antigravity.MODEL, 10)
            self.assertLess(time.monotonic() - start, 5)

    def test_unverifiable_native_trace_cannot_be_scored(self):
        for value in (b"", b"\x80", b"\x0a\xff", generation([]), generation(["send_message"])[:-1]):
            with self.subTest(value=value), self.assertRaises(antigravity_trace.TraceError):
                antigravity_trace.declared_tools(value, antigravity.MODEL, antigravity.DISPLAY_MODEL)
        with self.assertRaisesRegex(antigravity_trace.TraceError, "model and effort"):
            antigravity_trace.declared_tools(generation(["send_message"]), "other", antigravity.DISPLAY_MODEL)
        with self.assertRaisesRegex(antigravity_trace.TraceError, "conversation ID"):
            antigravity_trace.verified_tools("../game", antigravity.MODEL, antigravity.DISPLAY_MODEL)

    def test_rejects_mismatched_effort_and_reports_cli_startup_failure(self):
        with self.assertRaises(bench.BenchError):
            bench.make_plan(bench.parser().parse_args(["--agy-plan", "--reasoning-effort", "high"]))
        with patch.object(antigravity.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "Sign in")), \
                self.assertRaisesRegex(antigravity.AntigravityError, "Sign in"):
            antigravity.check_cli()
