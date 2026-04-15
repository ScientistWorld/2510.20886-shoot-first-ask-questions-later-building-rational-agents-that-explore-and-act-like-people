#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.guesswho import aggregate_guesswho


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Guess Who? results into scores.json format.")
    parser.add_argument("--input", default="/home/user/checkpoints/guesswho_results.json")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    with input_path.open() as handle:
        payload = json.load(handle)

    guesswho_results = {
        "guesswho_success": {
            "results": aggregate_guesswho(payload["games"]),
        }
    }

    output_path = Path(args.output)
    existing = {}
    if output_path.exists():
        with output_path.open() as handle:
            existing = json.load(handle)
    existing.setdefault("experiments", {}).update(guesswho_results)
    with output_path.open("w") as handle:
        json.dump(existing, handle, indent=2)
    print(f"Wrote Guess Who? scores to {output_path}")


if __name__ == "__main__":
    main()
