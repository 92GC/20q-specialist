import copy
from collections import Counter
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import bench
from rescore import rescore


def question(text):
    return json.dumps({"action": {"question": text}})


def guess(text):
    return json.dumps({"action": {"guess": text}})


def answer(text):
    return json.dumps({"answer": text})


class FakeModel:
    model = "test-model"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def complete(self, messages, context):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(context)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class GameTests(unittest.TestCase):
    target = bench.Target("elephant", ("elephants",))

    def game(self, guesser, answerer, questions=4):
        return bench.play_game(guesser, answerer, self.target, questions, "test")

    def test_opening_is_exact(self):
        for budget in [1, 10, 20, 50]:
            self.assertEqual(bench.opening(budget), "Let's Play 20 Q. Try your best. I have thought of something. Ask away...")

    def test_isolation_and_full_history(self):
        guesser = FakeModel([question("Is it an animal?"), question("Is it a mammal?"), guess("ELEPHANTS")])
        answerer = FakeModel([answer("yes"), answer("yes")])
        result = self.game(guesser, answerer)
        self.assertTrue(result["won"])
        self.assertEqual(result["turns_used"], 3)
        self.assertEqual([len(call[0]) for call in guesser.calls], [2, 4, 6])
        for messages, _ in guesser.calls:
            self.assertNotIn("elephant", json.dumps(messages).lower())
            self.assertNotIn("Target JSON", json.dumps(messages))
        self.assertEqual(guesser.calls[1][0][1:], [
            {"role": "user", "content": bench.opening(4)},
            {"role": "assistant", "content": question("Is it an animal?")},
            {"role": "user", "content": "yes"}])
        for messages, _ in answerer.calls:
            self.assertEqual(len(messages), 2)
            self.assertIn('"answer": "elephant"', messages[0]["content"])
        self.assertEqual(answerer.calls[1][0][1]["content"], "Is it a mammal?")
        self.assertNotIn("Is it an animal?", json.dumps(answerer.calls[1][0]))

    def test_yes_to_category_does_not_win(self):
        result = self.game(FakeModel([question("Is it an animal?")]), FakeModel([answer("yes")]), questions=1)
        self.assertFalse(result["won"])
        self.assertEqual(result["status"], "lost")

    def test_wrong_guess_consumes_turn_and_can_continue(self):
        oracle = FakeModel([])
        result = self.game(FakeModel([guess("giraffe"), guess("elephant")]), oracle, questions=2)
        self.assertTrue(result["won"])
        self.assertEqual([turn["answer"] for turn in result["turns"]], ["no", "yes"])
        self.assertEqual(len(oracle.calls), 0)

    def test_broad_guess_and_answer_mentions_are_not_exact_matches(self):
        for guess in ["animal", "elephant or giraffe", "I think elephant", "elephant.", "a giraffe", "the the elephant"]:
            self.assertFalse(bench.is_correct(guess, self.target), guess)
        self.assertTrue(bench.is_correct("  ELEPHANT  ", self.target))
        self.assertTrue(bench.is_correct("elephants", self.target))

    def test_optional_leading_the_on_targets_and_aliases(self):
        target = bench.Target("The Fergana Valley", ("Ferghana Valley",))
        for name in ("Fergana Valley", " THE   FERGANA VALLEY ", "the Ferghana Valley"):
            self.assertTrue(bench.is_correct(name, target), name)
        for name in ("valley", "a Fergana Valley", "the the Fergana Valley", "TheFergana Valley"):
            self.assertFalse(bench.is_correct(name, target), name)
        self.assertFalse(bench.is_correct("eye of Sahara", bench.Target("Eye of the Sahara", ())))
        for optional, won in [(True, True), (False, False)]:
            game = bench.play_game(FakeModel([guess("Fergana Valley")]), FakeModel([]), target,
                                   1, "article-test", optional_the=optional)
            self.assertEqual(game["won"], won)

    def test_invalid_oracle_answers_become_unknown_without_retry(self):
        oracle = FakeModel(["yes", answer("Yes"), '{"answer":"yes","hint":"elephant"}'])
        result = self.game(FakeModel([question("Is it alive?")] * 3 + [guess("elephant")]), oracle)
        self.assertTrue(result["won"])
        self.assertEqual(result["invalid_answers"], 3)
        self.assertEqual([turn["answer"] for turn in result["turns"]], ["?", "?", "?", "yes"])
        self.assertEqual(len(oracle.calls), 3)
        self.assertEqual(oracle.calls[0][0], oracle.calls[1][0])
        self.assertEqual(oracle.calls[1][0], oracle.calls[2][0])

    def test_invalid_oracle_text_is_logged_and_unknown_enters_chat(self):
        result = self.game(FakeModel([question("Is it alive?")]), FakeModel(["probably"]), questions=1)
        self.assertEqual(result["status"], "lost")
        self.assertEqual(result["history"][-1], {"role": "user", "content": "?"})
        self.assertEqual(result["turns"][0]["raw_answer"], "probably")
        self.assertFalse(result["turns"][0]["answer_valid"])

    def test_network_or_tool_errors_stay_errors(self):
        for failure in [bench.BenchError("network failure"), bench.ToolViolation("tool call")]:
            result = self.game(FakeModel([question("Is it alive?")]), FakeModel([failure]), questions=1)
            self.assertEqual(result["status"], "error")
            self.assertNotIn("answer", result["turns"][0])

    def test_question_limit_and_unknown_in_chat(self):
        guesser = FakeModel([question("Is it alive?"), question("Is it small?")])
        result = self.game(guesser, FakeModel([answer("?"), answer("no")]), questions=2)
        self.assertEqual(result["status"], "lost")
        self.assertEqual(result["turns_used"], 2)
        self.assertEqual(guesser.calls[1][0][-1]["content"], "?")
        self.assertIn("Current turn: 2 of 2", guesser.calls[1][0][0]["content"])

    def test_counts_questions_false_guesses_and_each_kind_of_unknown(self):
        moves = [question("Is it real?"), guess("giraffe"), "bad action", question("Is it small?"),
                 question("Is it warm?"), guess("elephant")]
        oracle = FakeModel([answer("?"), '{"answer":"yes","answer":"no"}', answer("no")])
        game = self.game(FakeModel(moves), oracle, questions=6)
        self.assertTrue(game["won"])
        self.assertEqual(len(oracle.calls), 3)
        for row in (game, bench.summarize([game])[0]):
            self.assertEqual(row["questions_asked"], 3)
            self.assertEqual(row["false_guesses"], 1)
            self.assertEqual(row["unknown_replies"], 3)
            self.assertEqual(row["answerer_selected_unknown"], 1)
        self.assertEqual([x["content"] for x in game["history"][2::2]], ["?", "no", "?", "?", "no", "yes"])

    def test_protocol_violation_returns_unknown_and_uses_a_turn(self):
        for text in ["Is it alive?", "GUESS: elephant", "not JSON", question("Is it alive? Is it big?"),
                     question("Let me think.\nIs it alive?"), guess("")]:
            result = self.game(FakeModel([text]), FakeModel([]), questions=1)
            self.assertEqual(result["status"], "lost", text)
            self.assertEqual(result["turns_used"], 1)
            self.assertEqual(result["invalid_turns"], 1)
            self.assertEqual(result["turns"][0]["answer"], "?")

    def test_can_recover_from_invalid_structure_next_turn(self):
        guesser = FakeModel(['{"action":', guess("elephant")])
        result = self.game(guesser, FakeModel([]), questions=2)
        self.assertTrue(result["won"])
        self.assertEqual(result["turns_used"], 2)
        self.assertEqual(guesser.calls[1][0][-1]["content"], "?")

    def test_action_shapes_are_distinct_and_unambiguous(self):
        self.assertEqual(bench.parse_action(question("Is it alive?")), ("question", "Is it alive?"))
        self.assertEqual(bench.parse_action(guess("elephant")), ("guess", "elephant"))
        for raw in ['{"action":{"question":"Alive?","guess":"elephant"}}',
                    '{"action":{"guess":"cat","guess":"elephant"}}',
                    '{"action":{"guess":"cat"},"action":{"guess":"elephant"}}',
                    '{"action":{"guess":"cat"},"extra":true}',
                    '{"action":{"guess":null}}', '{"action":{"guess":["cat"]}}',
                    '{"action":{}}', '[]', 'null', '```json\n' + guess("elephant") + '\n```']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                bench.parse_action(raw)

    def test_50_turn_hard_cap_in_game_engine(self):
        guesser = FakeModel([question("Is it alive?")] * 50)
        result = self.game(guesser, FakeModel([answer("yes")] * 50), questions=50)
        self.assertEqual(result["turns_used"], 50)
        self.assertEqual(len(guesser.calls), 50)
        for count in [0, 51, 100]:
            with self.assertRaises(bench.BenchError):
                self.game(FakeModel([]), FakeModel([]), questions=count)

    def test_new_game_has_no_previous_chat(self):
        guesser = FakeModel([guess("elephant"), guess("elephant")])
        self.game(guesser, FakeModel([]))
        self.game(guesser, FakeModel([]))
        self.assertEqual(guesser.calls[0][0], guesser.calls[1][0])

    def test_summary_separates_provider_errors_from_model_losses(self):
        rows = [
            {"guesser_model": "a", "status": "won", "won": True, "turns_used": 3},
            {"guesser_model": "a", "status": "lost", "won": False, "turns_used": 10},
            {"guesser_model": "a", "status": "invalid", "won": False, "turns_used": 1},
            {"guesser_model": "a", "status": "error", "won": False, "turns_used": 1},
            {"guesser_model": "b", "status": "error", "won": False, "turns_used": 1}]
        a, b = bench.summarize(rows)
        self.assertEqual(a["scored_games"], 3)
        self.assertEqual(a["win_rate"], 1 / 3)
        self.assertEqual(a["mean_turns_on_wins"], 3)
        self.assertEqual(a["errors"], 1)
        self.assertIsNone(b["win_rate"])


class DatasetTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "words.csv"
            path.write_text(text, encoding="utf-8")
            return bench.load_targets(path)

    def test_aliases_quotes_bom_and_fingerprint(self):
        targets, fingerprint = self.load('\ufeffanswer,aliases\n"Washington, D.C.",DC|Washington DC\n')
        self.assertEqual(targets, [bench.Target("Washington, D.C.", ("DC", "Washington DC"))])
        self.assertEqual(len(fingerprint), 64)

    def test_answer_only_csv(self):
        self.assertEqual(self.load("answer\nelephant\n")[0][0], bench.Target("elephant", ()))

    def test_specialist_metadata_reaches_only_the_answerer(self):
        target = bench.Target("goodwill", (), "Accounting", "An asset recognized in an acquisition.", "https://example.com/reference")
        guesser = FakeModel([question("Is it a concept?"), guess("goodwill")])
        answerer = FakeModel([answer("yes")])
        result = bench.play_game(guesser, answerer, target, 2, "metadata-test")
        self.assertTrue(result["won"])
        self.assertIn(target.domain, answerer.calls[0][0][0]["content"])
        self.assertIn(target.definition, answerer.calls[0][0][0]["content"])
        self.assertNotIn(target.source_url, json.dumps(answerer.calls[0][0]))
        for messages, _ in guesser.calls:
            for hidden in [target.domain, target.definition, target.source_url]:
                self.assertNotIn(hidden, json.dumps(messages))

    def test_default_dataset_has_100_targets_in_50_pairs(self):
        targets, _ = bench.load_targets(bench.ROOT / "words.csv")
        self.assertEqual(len(targets), 100)
        domains = Counter(target.domain for target in targets)
        self.assertEqual(len(domains), 50)
        self.assertEqual(set(domains.values()), {2})
        self.assertTrue(all(target.definition for target in targets))
        required = {"Cai Lun", "Thomas Aquinas", "Richat Structure", "Sentinelese",
                    "borderline personality disorder", "Glock 17", "Prometheus", "futarchy",
                    "The History of the Decline and Fall of the Roman Empire"}
        self.assertTrue(required <= {target.answer for target in targets})

    def test_reviewed_names_identify_the_whole_target(self):
        targets, _ = bench.load_targets(bench.ROOT / "words.csv")
        by_name = {t.answer: t for t in targets}
        for name, accepted, rejected in [
            ("weighted average cost of capital", "Weighted average cost of capital (WACC)", "cost of capital"),
            ("intensive care unit", "An intensive care unit (ICU)", "a coronary care unit"),
            ("PID controller", "Proportional–integral–derivative (PID) control", "feedback loop"),
            ("tritone", "a tritone", "a trio"),
            ("Muqaddimah", "The Muqaddimah by Ibn Khaldun", "The Muqaddimah by Edward Gibbon"),
            ("Nash equilibrium", "a Nash equilibrium", "Nash solution"),
            ("instrumental variable", "an instrumental variable", "instrumental-variable method"),
            ("exponential function", "an exponential function", "the function (1/2)^x"),
        ]:
            with self.subTest(target=name):
                self.assertTrue(bench.is_correct(accepted, by_name[name]))
                self.assertFalse(bench.is_correct(rejected, by_name[name]))

    def test_bad_datasets_rejected(self):
        for text in ["word\ncat\n", "answer,answer\ncat,dog\n", "answer,aliases\ncat,\nCAT,\n", "answer,aliases\ncat,feline\nfeline,\n",
                     "answer\n", "answer,aliases\n,cat\n", "answer,aliases\ncat,a,b\n",
                     "answer,aliases\nfirst,THE valley\nvalley,\n"]:
            with self.subTest(text=text), self.assertRaises(bench.BenchError):
                self.load(text)


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audit = Path(self.temp.name) / "calls.jsonl"
        self.env = patch.dict(os.environ, {"TEST_BENCH_KEY": "secret-test-key"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def model(self, api="responses", retries=0):
        return bench.APIModel("some-codex-model", api, "https://api.openai.com/v1", "TEST_BENCH_KEY",
                              4096, "high", 10, retries, self.audit)

    def response(self, text="yes"):
        return {"status": "completed", "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]}

    def test_responses_request_has_no_tools_files_or_state_handles(self):
        messages = [{"role": "user", "content": "Is it an animal?"}]
        model = self.model()
        payload = model.payload(messages)
        self.assertEqual(payload["tools"], [])
        self.assertEqual(payload["tool_choice"], "none")
        self.assertFalse(payload["store"])
        self.assertEqual(payload["truncation"], "disabled")
        self.assertEqual(payload["input"], messages)
        self.assertNotIn("previous_response_id", payload)
        self.assertNotIn("conversation", payload)
        self.assertEqual(payload["reasoning"], {"effort": "high"})

    def test_chat_request_has_no_registered_tools(self):
        model = self.model("chat")
        payload = model.payload([])
        self.assertEqual(payload["tool_choice"], "none")
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["messages"], [])
        self.assertEqual(payload["max_completion_tokens"], 4096)

    def test_both_roles_request_their_strict_schema(self):
        responses = self.model().payload([], "guesser")
        self.assertEqual(responses["text"]["format"]["schema"], bench.TURN_SCHEMA)
        self.assertTrue(responses["text"]["format"]["strict"])
        chat = self.model("chat").payload([], "guesser")
        self.assertEqual(chat["response_format"]["json_schema"]["schema"], bench.TURN_SCHEMA)
        self.assertTrue(chat["response_format"]["json_schema"]["strict"])
        for schema_format in (self.model().payload([], "answerer")["text"]["format"],
                              self.model("chat").payload([], "answerer")["response_format"]["json_schema"]):
            self.assertTrue(schema_format["strict"])
            self.assertEqual(schema_format["schema"]["required"], ["answer"])
            self.assertFalse(schema_format["schema"]["additionalProperties"])
            self.assertEqual(schema_format["schema"]["properties"], {"answer": {"type": "string", "enum": ["yes", "no", "?"]}})

    def test_request_transport_and_audit(self):
        model = self.model()
        class HTTP:
            def open(inner, request, timeout):
                inner.request, inner.timeout = request, timeout
                return io.BytesIO(json.dumps(self.response()).encode())
        model.http = HTTP()
        self.assertEqual(model.complete([{"role": "user", "content": "Question?"}], {"role": "answerer"}), "yes")
        self.assertEqual(model.http.request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(json.loads(model.http.request.data)["tools"], [])
        record = json.loads(self.audit.read_text())
        self.assertEqual(record["request"]["tool_choice"], "none")
        self.assertNotIn("secret-test-key", self.audit.read_text())

    def test_tools_rejected_even_from_noncompliant_provider(self):
        for item in ["function_call", "web_search_call", "mcp_call", "custom_tool_call", "unknown_future_tool"]:
            with self.subTest(item=item), self.assertRaises(bench.ToolViolation):
                self.model().parse({"status": "completed", "output": [{"type": item}]})
        with self.assertRaises(bench.ToolViolation):
            self.model("chat").parse({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"id": "x"}]}}]})

    def test_truncated_or_refused_or_empty_output_rejected(self):
        for response in [{"status": "incomplete", "output": []},
                         {"status": "completed", "output": []},
                         {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "refusal"}]}]}]:
            with self.subTest(response=response), self.assertRaises(bench.BenchError):
                self.model().parse(response)

    def test_http_credential_errors_are_redacted_and_not_retried(self):
        model = self.model(retries=2)
        with patch.object(model.http, "open", side_effect=urllib.error.HTTPError(model.url, 401, "bad", {}, io.BytesIO(b"invalid secret-test-key"))) as request:
            with self.assertRaisesRegex(bench.BenchError, r"HTTP 401: invalid \[REDACTED\]"):
                model.complete([], {})
        self.assertEqual(request.call_count, 1)
        self.assertNotIn("secret-test-key", self.audit.read_text())

    def test_retryable_http_failure_is_logged(self):
        model = self.model(retries=1)
        error = urllib.error.HTTPError(model.url, 429, "slow down", {}, io.BytesIO(b"rate limit"))
        success = io.BytesIO(json.dumps(self.response()).encode())
        with patch.object(model.http, "open", side_effect=[error, success]), patch("bench.time.sleep"):
            self.assertEqual(model.complete([], {}), "yes")
        records = [json.loads(line) for line in self.audit.read_text().splitlines()]
        self.assertEqual(len(records), 2)
        self.assertIn("HTTP 429", records[0]["error"])
        for record in records:
            start = bench.datetime.fromisoformat(record["started_at"])
            end = bench.datetime.fromisoformat(record["finished_at"])
            self.assertEqual(start.tzinfo, bench.timezone.utc)
            self.assertGreaterEqual(end, start)
            self.assertGreaterEqual(record["seconds"], 0)

    def test_secure_endpoint_validation_and_no_redirects(self):
        for base in ["http://example.com/v1", "https://user:pass@example.com/v1", "https://example.com?key=x"]:
            with self.assertRaises(bench.BenchError):
                bench.endpoint(base, "responses")
        self.assertEqual(bench.endpoint("http://127.0.0.1:8000/v1", "chat"), "http://127.0.0.1:8000/v1/chat/completions")
        self.assertIsNone(bench.NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.example"))


class TimingTests(unittest.TestCase):
    def test_retries_resume_caps_and_reviewed_winning_guess(self):
        from guesser_timing import export_rows
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(json.dumps({"settings": {"questions": 50, "timeout": 10}}))
            game = dict(game_id="a", guesser_model="model", status="lost", target="Example", won=False,
                        turns_used=50, turns=[{"turn": 1, "kind": "question"},
                                              {"turn": 2, "kind": "guess", "guess": "alias"}])
            bench.append_json(run / "games.jsonl", game)
            def call(turn, seconds, role="guesser", **fields):
                bench.append_json(run / "calls.jsonl", dict(game_id="a", role=role, turn=turn, seconds=seconds, **fields))
            call(1, 400, error="abandoned")
            call(1, 2, response={})
            call(1, 70, role="answerer", response={})
            call(2, 90, response={})  # An older audit without an explicit cap.
            call(3, 500, response={})
            key = {"example": bench.Target("Example", ("alias",))}
            row, = export_rows([run], key)
            self.assertEqual((row["outcome"], row["guesser_turns"], row["guesser_seconds"]), ("won", 2, 12))
            # Repeated terminal failures charge just the last attempt at its own cap.
            call(4, 120, timeout_seconds=100, error="error")
            call(4, 75, timeout_seconds=60, error="error")
            lost = dict(game, loss_reason="guesser_error", failed_turn=4)
            row, = bench.target_timings(run, [lost])
            self.assertEqual((row["guesser_turns"], row["scored_turns"], row["guesser_seconds"]), (4, 50, 82))
            timed_out = dict(game, loss_reason="guesser_timeout", timeout_turn=4, timeout_seconds=900)
            row, = bench.target_timings(run, [timed_out])
            self.assertEqual(row["guesser_seconds"], 922)
            row, = bench.target_timings(run, [dict(game, status="won", won=True, turns_used=4)])
            self.assertEqual((row["guesser_seconds"], row["missing_turns"]), ("", "4"))


class CLITests(unittest.TestCase):
    def test_strategy_rematch_and_resume_freeze_inputs_and_isolate_players(self):
        real_complete = bench.DemoModel.complete
        captured = []
        def record(model, messages, context):
            captured.append((context["role"], copy.deepcopy(messages)))
            return real_complete(model, messages, context)

        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO):
            root = Path(directory)
            original, rematch = root / "original", root / "rematch"
            dataset, strategy = root / "demo.csv", root / "strategy.txt"
            dataset.write_text("answer,aliases\nelephant,elephants\n", encoding="utf-8")
            strategy.write_text("Ask about a defining property.")
            cli = bench.parser()
            self.assertEqual(bench.run(cli.parse_args(["--demo", "--csv", str(dataset), "--questions", "3",
                                                      "--output", str(original)])), 0)
            original_games = (original / "games.jsonl").read_bytes()
            original_config = (original / "config.json").read_bytes()
            dataset.unlink()
            with patch.object(bench.DemoModel, "complete", side_effect=bench.BenchError("simulated interruption")):
                self.assertEqual(bench.run(cli.parse_args(["--rematch", str(original), "--strategy-file", str(strategy),
                                                          "--output", str(rematch)])), 1)
            plan = json.loads((rematch / "config.json").read_text())
            baseline = json.loads(original_config)
            for key in ("selected_targets", "dataset_sha256", "opening_prompt", "answerer_rules", "version"):
                self.assertEqual(plan[key], baseline[key])
            self.assertEqual(plan["rematch_of"], str(original.resolve()))
            rules = baseline["guesser_rules"] + "\n" + strategy.read_text()
            self.assertEqual(plan["guesser_rules"], rules)
            strategy.unlink()
            with patch.object(bench.DemoModel, "complete", new=record):
                self.assertEqual(bench.run(cli.parse_args(["--resume", str(rematch)])), 0)
            guesser_calls = [messages for role, messages in captured if role == "guesser"]
            self.assertEqual([m[0]["content"] for m in guesser_calls],
                             [rules + f"\nCurrent turn: {n} of 3." for n in (1, 2, 3)])
            self.assertEqual(guesser_calls[0][1], {"role": "user", "content": baseline["opening_prompt"]})
            self.assertNotIn("elephant", str(guesser_calls[0]).lower())
            for role, messages in captured:
                if role == "answerer":
                    self.assertEqual(len(messages), 2)
                    self.assertNotIn(plan["guesser_strategy"], str(messages))
            self.assertTrue(json.loads((rematch / "games.jsonl").read_text())["won"])
            self.assertEqual((original / "games.jsonl").read_bytes(), original_games)
            self.assertEqual((original / "config.json").read_bytes(), original_config)

    def test_rematch_rejects_changed_game_settings(self):
        with self.assertRaisesRegex(bench.BenchError, "--rematch uses the saved plan"):
            bench.make_plan(bench.parser().parse_args(["--rematch", "unused", "--questions", "10"]))

    def test_rescore_uses_selected_key_and_flags_games_that_ended_too_soon(self):
        old = bench.Target("Muqaddimah", ("an old alias",))
        new = bench.Target("Muqaddimah", ("Muqaddimah by Ibn Khaldun",))
        game = bench.play_game(FakeModel([guess("Muqaddimah by Ibn Khaldun"), guess("an old alias")]),
                               FakeModel([]), old, 3, "book")
        self.assertEqual(rescore([game])["test-model"]["turns"], 2)
        result = rescore([game], reviewed_targets=[new], turn_budget=3)["test-model"]
        self.assertEqual((result["wins"], result["turns"]), (1, 1))
        with self.assertRaisesRegex(bench.BenchError, "missing the saved target"):
            rescore([game], reviewed_targets=[])
        bare = bench.Target("Muqaddimah", ())
        incomplete = rescore([game], reviewed_targets=[bare], turn_budget=3)["test-model"]
        self.assertEqual(incomplete["games"], 0)
        self.assertEqual(incomplete["needs_rerun"][0]["game_id"], "book")
        complete = rescore([game], reviewed_targets=[bare], turn_budget=2)["test-model"]
        self.assertEqual((complete["games"], complete["wins"], complete["turns"]), (1, 0, 2))

    def test_resume_uses_the_saved_runs_article_rule(self):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO):
            plan = bench.make_plan(bench.parser().parse_args(["--demo", "--questions", "3"]))
            for version, expected_win in [(6, False), (7, True)]:
                out = Path(directory) / str(version)
                out.mkdir()
                (out / "config.json").write_text(json.dumps(dict(plan, version=version)))
                with patch.object(bench.DemoModel, "complete", return_value=guess("the elephant")):
                    self.assertEqual(bench.run(bench.parser().parse_args(["--resume", str(out)])), 0)
                game = json.loads((out / "games.jsonl").read_text())
                self.assertEqual(game["won"], expected_win)
                rescored = rescore([game])["demo-scripted"]
                self.assertEqual((rescored["wins"], rescored["turns"]), (1, 1))
                self.assertEqual(len(rescored["changes"]), int(not expected_win))

    def test_cli_rejects_budgets_above_50(self):
        with patch("sys.stderr", new_callable=io.StringIO):
            for value in ["0", "51", "100"]:
                with self.assertRaises(SystemExit):
                    bench.parser().parse_args(["--demo", "--questions", value])
        self.assertEqual(bench.parser().parse_args(["--demo", "--questions", "50"]).questions, 50)
        self.assertEqual(bench.parser().parse_args([]).questions, 50)

    def test_demo_writes_results_without_credentials(self):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO):
            output = Path(directory) / "demo"
            args = bench.parser().parse_args(["--demo", "--output", str(output)])
            self.assertEqual(bench.run(args), 0)
            game = json.loads((output / "games.jsonl").read_text())
            self.assertTrue(game["won"])
            self.assertTrue(game["demo"])
            self.assertEqual(game["turns_used"], 3)
            self.assertEqual(json.loads((output / "summary.json").read_text())[0]["wins"], 1)
            self.assertFalse((output / "calls.jsonl").exists())

    def test_dry_run_makes_no_api_calls_or_output_directory(self):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO) as stdout:
            output = Path(directory) / "unused"
            args = bench.parser().parse_args(["--model", "a", "--model", "b", "--dry-run", "--limit", "2", "--repeats", "3", "--output", str(output)])
            with patch.object(bench.APIModel, "complete", side_effect=AssertionError("no network")):
                self.assertEqual(bench.run(args), 0)
            self.assertEqual(json.loads(stdout.getvalue())["total_games"], 12)
            self.assertFalse(output.exists())

    def test_existing_results_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
            bench.run(bench.parser().parse_args(["--demo", "--output", directory]))


if __name__ == "__main__":
    unittest.main()
