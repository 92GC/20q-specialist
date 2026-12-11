import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import bench
import chatgpt_plan as plan


def stream(*events):
    return io.BytesIO("".join("data: %s\r\n\r\n" % json.dumps(e) for e in events).encode())


def completed(text):
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    return stream({"type": "response.output_item.done", "item": item},
                  {"type": "response.completed", "response": {"status": "completed", "output": []}})


class SubscriptionTests(unittest.TestCase):
    def test_resume_skips_scored_game_and_reuses_unanswered_question(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "targets.csv"
            data.write_text("answer\napple\npear\n")
            out = Path(directory) / "run"
            args = bench.parser().parse_args(["--chatgpt-plan", "--http-retries", "0",
                                               "--csv", str(data), "--output", str(out)])
            resume = bench.parser().parse_args(["--resume", str(out), "--guesser-timeout", "900"])
            http = Mock()
            http.open.side_effect = [completed('{"action":{"guess":"apple"}}'),
                                     completed('{"action":{"question":"Is it edible?"}}'), stream()]
            with (patch.object(plan.PlanSession, "access_token", return_value="test-token"),
                  patch("bench.urllib.request.build_opener", return_value=http),
                  patch("sys.stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.run(args), 1)
                first, partial = list(bench.read_records(out / "games.jsonl"))
                self.assertEqual(partial["status"], "error")
                original_config = (out / "config.json").read_bytes()
                failed_payload = http.open.call_args.args[0].data
                data.unlink()  # The saved run contains its exact targets and aliases.
                http.reset_mock()
                http.open.side_effect = [completed('{"answer":"yes"}'), completed('{"action":{"guess":"pear"}}')]
                self.assertEqual(bench.run(resume), 0)
                self.assertEqual(http.open.call_count, 2)
                self.assertEqual(http.open.call_args_list[0].args[0].data, failed_payload)
                self.assertEqual([call.kwargs["timeout"] for call in http.open.call_args_list], [180, 900])
                self.assertEqual((out / "config.json").read_bytes(), original_config)
                self.assertEqual(bench.run(resume), 0)
                self.assertEqual(http.open.call_count, 2)
            saved_first, last = list(bench.read_records(out / "games.jsonl"))
            self.assertEqual(first, saved_first)
            self.assertEqual(last["turns_used"], 2)
            self.assertEqual(last["history"][-3]["content"], "yes")
            self.assertEqual(json.loads((out / "summary.json").read_text())[0]["wins"], 2)
            self.assertEqual(len(list(bench.read_records(out / "calls.jsonl"))), 5)

    def test_premature_stream_end_retries_same_call(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            demo_csv = Path(directory) / "demo.csv"
            demo_csv.write_text("answer,aliases\nelephant,elephants\n", encoding="utf-8")
            args = bench.parser().parse_args(["--chatgpt-plan", "--csv", str(demo_csv),
                                              "--output", str(out)])
            http = Mock()
            http.open.side_effect = [stream(), completed('{"action":{"guess":"elephant"}}')]
            with (patch.object(plan.PlanSession, "access_token", return_value="test-token"),
                  patch("bench.urllib.request.build_opener", return_value=http),
                  patch("bench.time.sleep"), patch("sys.stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.run(args), 0)
            self.assertEqual(http.open.call_args_list[0].args[0].data, http.open.call_args_list[1].args[0].data)
            records = list(bench.read_records(out / "calls.jsonl"))
            self.assertEqual([r["attempt"] for r in records], [1, 2])
            self.assertIn("stream ended", records[0]["error"])

    def test_plan_game_uses_subscription_for_both_players(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            demo_csv = Path(directory) / "demo.csv"
            demo_csv.write_text("answer,aliases\nelephant,elephants\n", encoding="utf-8")
            args = bench.parser().parse_args(["--chatgpt-plan", "--csv", str(demo_csv),
                                               "--output", str(output)])
            replies = [completed(json.dumps({"action": {"question": "Is it an animal?"}})),
                       completed('{"answer":"?"}'), completed('{"action":{"guess":"mouse"}}'),
                       completed('{"action":{"guess":"elephant"}}')]
            http = Mock()
            http.open.side_effect = replies
            with (patch.dict(os.environ, {"OPENAI_API_KEY": "wrong-key", "OPENAI_BASE_URL": "https://example.org"}),
                  patch.object(plan.PlanSession, "access_token", return_value="test-oauth"),
                  patch("bench.urllib.request.build_opener", return_value=http),
                  patch("sys.stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.run(args), 0)
            requests = [call.args[0] for call in http.open.call_args_list]
            payloads = [json.loads(r.data) for r in requests]
            for request, payload in zip(requests, payloads):
                self.assertEqual(request.full_url, plan.RESOURCE + "/responses")
                self.assertEqual(request.get_header("Authorization"), "Bearer test-oauth")
                self.assertEqual((payload["tools"], payload["tool_choice"]), ([], "none"))
                self.assertTrue(payload["stream"])
                self.assertFalse(payload["store"])
                self.assertTrue(payload["text"]["format"]["strict"])
                self.assertEqual(payload["input"][0]["role"], "developer")
                self.assertTrue({"max_output_tokens", "truncation", "previous_response_id", "conversation"}.isdisjoint(payload))
            self.assertEqual([len(p["input"]) for p in payloads], [2, 2, 4, 6])
            self.assertIn("elephant", payloads[1]["input"][0]["content"])
            self.assertNotIn("elephant", json.dumps(payloads[0]["input"]))
            self.assertEqual([p["reasoning"]["effort"] for p in payloads], ["xhigh", "low", "xhigh", "xhigh"])
            self.assertEqual(payloads[1]["text"]["format"]["schema"], bench.ANSWER_SCHEMA)
            summary = json.loads((output / "summary.json").read_text())[0]
            self.assertEqual([summary[k] for k in ("wins", "questions_asked", "false_guesses", "unknown_replies")],
                             [1, 1, 1, 1])
            self.assertNotIn("test-oauth", (output / "calls.jsonl").read_text())

    def test_plan_never_forwards_credentials_to_custom_endpoint(self):
        args = bench.parser().parse_args(["--chatgpt-plan", "--base-url", "https://example.org"])
        with patch.object(plan.PlanSession, "access_token") as auth, self.assertRaises(bench.BenchError):
            bench.run(args)
        auth.assert_not_called()

    def test_stream_errors_truncation_and_tools_abort_the_game(self):
        for body in [stream({"type": "response.output_text.delta", "delta": "yes"}),
                     stream({"type": "response.failed", "response": {"error": {"code": "quota"}}}),
                     stream({"type": "response.incomplete", "response": {}}),
                     stream({"type": "response.output_item.added", "item": {"type": "function_call"}})]:
            with self.subTest(body=body), self.assertRaises(plan.PlanError):
                plan.read_stream(body)

    def test_subscription_error_retries_are_bounded_and_reuse_the_answer_request(self):
        generic = {"type": "error"}
        busy = {"type": "error", "error": {"code": "server_error", "message": "temporarily busy"}}
        quota = {"type": "error", "error": {"type": "insufficient_quota", "message": "limit reached test-token"}}
        cases = [([generic, busy, None], None), ([generic] * 3, "response failed"), ([quota], "insufficient_quota")]
        for events, failure in cases:
            with self.subTest(events=events), tempfile.TemporaryDirectory() as directory:
                audit = Path(directory) / "calls.jsonl"
                session = Mock()
                session.access_token.return_value = "test-token"
                model = bench.APIModel("gpt-6.2-astra", "responses", bench.PLAN_BASE, "OPENAI_API_KEY",
                                       None, "low", 360, 2, audit, plan_session=session)
                model.http = Mock()
                model.http.open.side_effect = [completed('{"answer":"yes"}') if e is None else stream(e) for e in events]
                messages = [{"role": "user", "content": "Is it a place?"}]
                ctx = {"game_id": "row8", "turn": 15, "role": "answerer"}
                with patch("bench.time.sleep"):
                    if failure:
                        with self.assertRaisesRegex(bench.BenchError, failure):
                            model.complete(messages, ctx)
                    else:
                        self.assertEqual(model.complete(messages, ctx), '{"answer":"yes"}')
                attempts = list(bench.read_records(audit))
                self.assertEqual(len(attempts), len(events))
                self.assertTrue(all(a["request"] == attempts[0]["request"] for a in attempts))
                self.assertNotIn("test-token", audit.read_text())

    def test_tokens_rotate_once_and_are_saved_privately(self):
        with tempfile.TemporaryDirectory() as directory:
            session = plan.PlanSession(Mock())
            session.directory = Path(directory)
            registered = {"client_id": "test-client", "subject": "test-user"}
            tokens = {"access_token": "first", "refresh_token": "refresh1", "expires_in": 3600,
                      "scope": plan.PLAN_SCOPE}
            with patch.object(session, "_sign_in", return_value=(registered, tokens)) as login:
                self.assertEqual(session.access_token(), "first")
                self.assertEqual(session.access_token(), "first")
                login.assert_called_once()
            self.assertEqual((session.directory / "session.json").stat().st_mode & 0o777, 0o600)
            with patch("chatgpt_plan.time.time", return_value=time.time() + 3601), patch.object(
                    session, "_exchange", return_value={"access_token": "second", "refresh_token": "refresh2",
                                                        "expires_in": 3600}) as refresh:
                self.assertEqual(session.access_token(), "second")
                self.assertEqual(session.access_token(), "second")
                refresh.assert_called_once_with({"grant_type": "refresh_token", "client_id": "test-client",
                                                 "refresh_token": "refresh1"})
            self.assertEqual(session._load("session.json")["refresh_token"], "refresh2")

    def test_missing_plan_consent_does_not_store_access_token(self):
        with tempfile.TemporaryDirectory() as directory:
            session = plan.PlanSession(Mock())
            session.directory = Path(directory)
            with patch.object(session, "_sign_in", return_value=({"client_id": "client"},
                              {"access_token": "private", "scope": "openid", "expires_in": 3600})):
                with self.assertRaisesRegex(plan.PlanError, "plan usage"):
                    session.access_token()
            self.assertFalse((session.directory / "session.json").exists())
