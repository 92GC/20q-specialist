import json
import tempfile
import unittest
from pathlib import Path

import audit_guesses
from bench import Target


class AuditGuessesTests(unittest.TestCase):
    def test_flags_parenthetical_and_dash_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            games = [
                {
                    "game_id": "m/r1/row1",
                    "target": "Sparta",
                    "aliases": ["ancient Sparta"],
                    "guesser_model": "m",
                    "status": "lost",
                    "won": False,
                    "turns_used": 50,
                    "turns": [
                        {"turn": 24, "kind": "guess", "guess": "Sparta, Greece"},
                    ],
                },
                {
                    "game_id": "m/r1/row2",
                    "target": "Richat Structure",
                    "aliases": ["Eye of the Sahara"],
                    "guesser_model": "m",
                    "status": "won",
                    "won": True,
                    "turns_used": 22,
                    "turns": [
                        {"turn": 20, "kind": "guess", "guess": "Richat Structure (Eye of the Sahara)"},
                        {"turn": 22, "kind": "guess", "guess": "Richat Structure"},
                    ],
                },
                {
                    "game_id": "m/r1/row3",
                    "target": "Sparta",
                    "aliases": ["ancient Sparta"],
                    "guesser_model": "m",
                    "status": "lost",
                    "won": False,
                    "turns_used": 50,
                    "turns": [
                        {"turn": 30, "kind": "guess", "guess": "Athens"},
                    ],
                },
            ]
            (run_dir / "games.jsonl").write_text(
                "\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8"
            )
            res = audit_guesses.audit_run(run_dir, turn_budget=50)
            self.assertEqual(len(res["flagged_missed_wins"]), 1)
            self.assertEqual(res["flagged_missed_wins"][0]["target"], "Sparta")
            self.assertEqual(len(res["flagged_earlier_wins"]), 1)
            self.assertEqual(res["flagged_earlier_wins"][0]["target"], "Richat Structure")

            # After adding reviewed aliases, both are resolved cleanly.
            reviewed = [
                Target("Sparta", ("ancient Sparta", "Sparta, Greece")),
                Target("Richat Structure", ("Eye of the Sahara", "Richat Structure (Eye of the Sahara)")),
            ]
            clean = audit_guesses.audit_run(run_dir, reviewed_targets=reviewed, turn_budget=50)
            self.assertEqual(clean["flagged_missed_wins"], [])
            self.assertEqual(clean["flagged_earlier_wins"], [])


if __name__ == "__main__":
    unittest.main()
