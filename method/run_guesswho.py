#!/usr/bin/env python3
from __future__ import annotations

import argparse

from method.guesswho import run_guesswho


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Guess Who? Bayesian information-seeking benchmark.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["llama4scout_lm", "llama4scout_bayes_qm", "gpt4o_lm", "gpt4o_bayes_qm"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", default="/home/user/checkpoints/guesswho_results.json")
    args = parser.parse_args()
    payload = run_guesswho(args.strategies, args.seeds, args.output)
    print(f"Wrote {len(payload['games'])} Guess Who? games to {args.output}")


if __name__ == "__main__":
    main()
