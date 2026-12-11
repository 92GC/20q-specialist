#!/usr/bin/env python3
"""Re-score saved explicit guesses with the current name matcher, entirely offline."""

import argparse
import json
from pathlib import Path

from bench import BenchError, Target, is_correct, load_targets, normalize, read_records, score_legacy_neon_skip


def score_guesses(game, target, turn_budget):
    first = next((event for event in game["turns"]
                  if event["kind"] == "guess" and is_correct(event["guess"], target)), None)
    if first is not None:
        return "won", first["turn"], first["guess"]
    turns = game["turns_used"]
    if game["won"] and (turn_budget is None or turns < turn_budget):
        # The old scorer stopped the game here. The unused turns have no transcript.
        return "needs_rerun", turns, None
    return "lost", turns, None


def rescore(games, *, reviewed_targets=None, turn_budget=None):
    key = ({normalize(t.answer): t for t in reviewed_targets}
           if reviewed_targets is not None else None)
    by_model = {}
    for recorded in games:
        game = score_legacy_neon_skip(recorded, turn_budget)
        if game["status"] not in ("won", "lost"):
            continue
        model = game["guesser_model"]
        totals = by_model.setdefault(model, {"games": 0, "recorded_wins": 0, "wins": 0,
                                              "recorded_turns": 0, "turns": 0, "changes": []})
        target = Target(game["target"], tuple(game["aliases"]))
        if key is not None:
            if normalize(target.answer) not in key:
                raise BenchError(f"Reviewed CSV is missing the saved target {target.answer!r}.")
            target = key[normalize(target.answer)]
        status, turns, guess = score_guesses(game, target, turn_budget)
        won = status == "won"
        if status == "needs_rerun":
            totals.setdefault("needs_rerun", []).append({"game_id": game["game_id"],
                                                        "target": target.answer, "turn": turns})
            continue
        totals["games"] += 1
        totals["recorded_wins"] += int(game["won"])
        totals["wins"] += int(won)
        totals["recorded_turns"] += recorded["turns_used"]
        totals["turns"] += turns
        if game is not recorded or won != game["won"] or turns != game["turns_used"]:
            totals["changes"].append({"game_id": game["game_id"], "target": target.answer,
                                      "recorded_status": recorded["status"], "recorded_turns": recorded["turns_used"],
                                      "status": status, "turn": turns, "guess": guess})
    return by_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--csv", type=Path, help="Use this reviewed answer key instead of the aliases frozen in each game.")
    args = parser.parse_args()
    path = args.run_directory / "games.jsonl"
    if not path.is_file():
        parser.error(f"No saved games file at {path}")
    try:
        reviewed = load_targets(args.csv)[0] if args.csv else None
        config = args.run_directory / "config.json"
        budget = json.loads(config.read_text(encoding="utf-8"))["settings"]["questions"] if config.exists() else None
        scores = rescore(read_records(path), reviewed_targets=reviewed, turn_budget=budget)
    except (BenchError, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(scores, ensure_ascii=False, indent=2))
