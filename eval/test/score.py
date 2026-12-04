#!/usr/bin/env python3
"""Score the hidden CaptainQA test slice.

Self-contained: uses only ``eval/test/engine.py`` (a frozen copy of the public
engine) and ``eval/test/boards.json`` (240 boards drawn from the paper's board
prior with a secret seed, plus per-game seeds).  Every Captain listed in the
registry (default ``method/captains.json``) is run as a subprocess and plays
every game; the evaluator's Random and Greedy baselines play the same games.
While Captains run, the board file is taken off disk (kept only in this
process's memory) and restored afterwards.  Every scored number is computed
here from the games.  Writes ``scoring/scores_test.json``.  Run with
``python3 -I``.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
from pathlib import Path  # noqa: E402

import engine  # noqa: E402  (eval/test/engine.py, never the public copy)

ROOT = Path(HERE).resolve().parents[1]
BOARDS = Path(HERE) / "boards.json"
EXPECTED_CAPTAINS = ("bayes_qmd", "bayes_qm", "bayes_m")


def load_games(raw: bytes, limit: int | None = None) -> list[dict]:
    data = json.loads(raw.decode("utf-8"))
    games = []
    for i, g in enumerate(data["games"]):
        engine.validate_true_board(g["board"])
        games.append({"game_id": f"test-{i:03d}", "board": g["board"],
                      "captain_seed": int(g["captain_seed"]), "noise_seed": int(g["noise_seed"]),
                      "eig_seed": int(g["eig_seed"])})
    return games[:limit] if limit else games


def _restore(raw: bytes) -> None:
    if not BOARDS.exists():
        tmp = BOARDS.with_name(".boards.json.restore")
        tmp.write_bytes(raw)
        os.replace(tmp, BOARDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the hidden CaptainQA test slice.")
    parser.add_argument("--registry", default=str(ROOT / "method" / "captains.json"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--games-out", default=None, help="optional per-game results file")
    parser.add_argument("--workers", type=int, default=engine.default_workers())
    parser.add_argument("--limit", type=int, default=None, help="score only the first N games (smoke tests)")
    args = parser.parse_args()

    raw = BOARDS.read_bytes()
    games = load_games(raw, args.limit)

    def _on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, _on_signal)
    main_pid = os.getpid()
    try:
        BOARDS.unlink()  # the hidden boards exist only in memory while Captains run
        out = engine.score_split(
            "test", games, Path(args.registry), Path(args.output), EXPECTED_CAPTAINS,
            root=str(ROOT), workers=args.workers,
            log_dir=str(ROOT / "checkpoints" / "eval_logs" / "test"),
            games_out=Path(args.games_out) if args.games_out else None)
    finally:
        if os.getpid() == main_pid:
            _restore(raw)
    print(json.dumps(out["experiments"], indent=2))
    print(f"Wrote test scores to {args.output}")


if __name__ == "__main__":
    main()
