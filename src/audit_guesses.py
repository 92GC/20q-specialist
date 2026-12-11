#!/usr/bin/env python3
"""Post-run audit script to catch strict string-matching false negatives on explicit guesses.

Run automatically at the end of bench.py, or standalone:
    python3 audit_guesses.py results/amazon-ergo-1-0 --csv words.csv
    python3 audit_guesses.py results/amazon-ergo-1-0 --csv words.csv --all-losses
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from bench import Target, is_correct, load_targets, normalize, read_records, score_legacy_neon_skip
from rescore import score_guesses


def _loose_norm(text):
    """Aggressive normalization (diacritics, dashes, punctuation, articles) for flagging candidates."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[\u2010-\u2015\-_/]+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _token_set(text):
    return set(_loose_norm(text).split())


def _flag_reason(guess, target):
    """Return a short reason string if an uncredited guess looks like a near-match to target/aliases."""
    g_loose = _loose_norm(guess)
    if not g_loose:
        return None
    g_tokens = _token_set(guess)
    refs = [target.answer, *target.aliases]
    for ref in refs:
        r_loose = _loose_norm(ref)
        if not r_loose:
            continue
        if g_loose == r_loose:
            return f"loose-normalized match to {ref!r}"
        # Parenthetical or qualified form containing the exact normalized target/alias
        if len(r_loose) >= 4 and re.search(rf"(?:^|\s){re.escape(r_loose)}(?:\s|$)", g_loose):
            return f"contains accepted name {ref!r}"
        # High token overlap (e.g. 'Reed-Solomon error correction' vs 'Reed-Solomon code')
        r_tokens = _token_set(ref)
        if len(r_tokens) >= 2 and len(g_tokens & r_tokens) / max(len(r_tokens), 1) >= 0.75:
            return f"high token overlap with {ref!r}"
    return None


def audit_run(run_dir, *, reviewed_targets=None, turn_budget=None):
    """Scan all uncredited explicit guesses up to each game's scored stopping turn."""
    run_path = Path(run_dir)
    games_path = run_path / "games.jsonl"
    if not games_path.exists():
        raise FileNotFoundError(f"No games.jsonl found in {run_path}")
    games = list(read_records(games_path))
    key = ({normalize(t.answer): t for t in reviewed_targets}
           if reviewed_targets is not None else None)

    flagged_losses = []
    flagged_earlier = []
    total_uncredited = 0

    for recorded in games:
        game = score_legacy_neon_skip(recorded, turn_budget)
        if game["status"] not in ("won", "lost"):
            continue
        target = Target(game["target"], tuple(game["aliases"]))
        if key is not None:
            target = key.get(normalize(game["target"]), target)
        outcome, stop_turn, _ = score_guesses(game, target, turn_budget)

        for event in game["turns"]:
            if event["turn"] > stop_turn:
                break
            if event.get("kind") != "guess":
                continue
            guess = event.get("guess", "")
            if is_correct(guess, target):
                continue
            total_uncredited += 1
            reason = _flag_reason(guess, target)
            if reason:
                entry = {
                    "game_id": game["game_id"],
                    "target": target.answer,
                    "turn": event["turn"],
                    "scored_turns": stop_turn,
                    "guess": guess,
                    "reason": reason,
                }
                if outcome != "won":
                    flagged_losses.append(entry)
                else:
                    flagged_earlier.append(entry)

    return {
        "run": str(run_path),
        "games": len(games),
        "total_uncredited_guesses": total_uncredited,
        "flagged_missed_wins": flagged_losses,
        "flagged_earlier_wins": flagged_earlier,
    }


def format_report(result):
    lines = [
        f"Guess audit ({result['run']}): {result['games']} games, "
        f"{result['total_uncredited_guesses']} uncredited explicit guesses.",
        f"  Suspected missed wins (losses): {len(result['flagged_missed_wins'])}",
        f"  Suspected earlier-turn wins:    {len(result['flagged_earlier_wins'])}",
    ]
    for item in result["flagged_missed_wins"]:
        lines.append(
            f"  [MISSED WIN?] {item['target']} (T{item['turn']}): {item['guess']!r} — {item['reason']}"
        )
    for item in result["flagged_earlier_wins"]:
        lines.append(
            f"  [EARLIER?]    {item['target']} (T{item['turn']} vs T{item['scored_turns']}): "
            f"{item['guess']!r} — {item['reason']}"
        )
    if not result["flagged_missed_wins"] and not result["flagged_earlier_wins"]:
        lines.append("  Clean: no strict-matching false negatives detected.")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Audit uncredited explicit guesses to catch strict string-matching false negatives."
    )
    p.add_argument("run_dir", type=Path, help="Results directory containing games.jsonl.")
    p.add_argument("--csv", "--answer-key", dest="csv", type=Path,
                   help="Optional reviewed answer-key CSV (e.g. words.csv).")
    p.add_argument("--turn-budget", type=int, default=50, help="Turn budget (default: 50).")
    p.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = p.parse_args(argv)

    reviewed = load_targets(args.csv)[0] if args.csv else None
    result = audit_run(args.run_dir, reviewed_targets=reviewed, turn_budget=args.turn_budget)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
