#!/usr/bin/env python3
"""Export per-target guesser latency from one or more saved benchmark runs."""

import argparse
import json
from pathlib import Path

from bench import (BenchError, load_targets, normalize, read_records, score_legacy_neon_skip,
                   target_timings, write_timing_csv)
from rescore import score_guesses


def export_rows(directories, key):
    for directory in directories:
        plan = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if plan.get("demo") or not (directory / "games.jsonl").is_file():
            raise BenchError(f"Expected saved live games in {directory}.")
        budget = plan["settings"]["questions"]
        games = []
        outcomes = {}
        for record in read_records(directory / "games.jsonl"):
            game = score_legacy_neon_skip(record, budget)
            if game["status"] not in ("won", "lost"):
                continue
            if key is not None:
                target = key.get(normalize(game["target"]))
                if target is None:
                    raise BenchError(f"Reviewed key is missing {game['target']!r}.")
                status, turns, _ = score_guesses(game, target, budget)
                if status == "needs_rerun":
                    raise BenchError(f"{game['game_id']} ended early with the old key and needs a rerun.")
                outcomes[game["game_id"]] = (status, turns)
            games.append(game)
        yield from target_timings(directory, games, outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Destination CSV.")
    parser.add_argument("--answer-key", type=Path, help="Stop at the first guess accepted by this reviewed key.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or (args.answer_key and args.answer_key.resolve() == args.output.resolve()):
        parser.error("Choose a destination CSV separate from the answer key.")
    try:
        key = {normalize(t.answer): t for t in load_targets(args.answer_key)[0]} if args.answer_key else None
        write_timing_csv(args.output, export_rows(args.runs, key))
    except (BenchError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
