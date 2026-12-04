#!/usr/bin/env python3
"""Score the visible CaptainQA train slice.

Plays the paper's own CaptainQA protocol: the 18 human-study boards B01-B18,
3 seeds each (54 games), max 15 questions / 40 moves, a BSC(0.1) Spotter.
Every Captain listed in the registry (default ``method/captains.json``) is run
as a subprocess and plays every game; the evaluator's Random and Greedy
baselines play the same games.  All scored numbers are computed here from the
games themselves.  Writes ``scoring/scores_train.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import engine  # noqa: E402  (public engine)

HERE = Path(__file__).resolve().parent
EXPECTED_CAPTAINS = ("bayes_qmd", "bayes_qm", "bayes_m")


def load_games(limit: int | None = None) -> list[dict]:
    data = json.loads((HERE / "boards.json").read_text())
    games = []
    for b_index, (board_id, board) in enumerate(sorted(data["boards"].items())):
        engine.validate_true_board(board)
        for seed in data["seeds"]:
            games.append({
                "game_id": f"train-{board_id}-s{seed}",
                "board": board,
                "captain_seed": 1_000_003 * (b_index + 1) + 7919 * seed + 1,
                "noise_seed": 2_000_029 * (b_index + 1) + 104_729 * seed + 2,
                "eig_seed": 3_000_017 * (b_index + 1) + 1_299_709 * seed + 3,
            })
    return games[:limit] if limit else games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(ROOT / "method" / "captains.json"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--games-out", default=None, help="optional per-game results file")
    parser.add_argument("--workers", type=int, default=engine.default_workers())
    parser.add_argument("--limit", type=int, default=None, help="score only the first N games (smoke tests)")
    args = parser.parse_args()

    games = load_games(args.limit)
    out = engine.score_split(
        "train", games, Path(args.registry), Path(args.output), EXPECTED_CAPTAINS,
        root=str(ROOT), workers=args.workers,
        log_dir=str(ROOT / "checkpoints" / "eval_logs" / "train"),
        games_out=Path(args.games_out) if args.games_out else None)
    print(json.dumps(out["experiments"], indent=2))
    print(f"Wrote train scores to {args.output}")


if __name__ == "__main__":
    main()
