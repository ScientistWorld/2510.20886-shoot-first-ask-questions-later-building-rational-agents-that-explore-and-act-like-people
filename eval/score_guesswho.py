#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def aggregate_guesswho(games: list[dict]) -> dict:
    """Aggregate raw Guess Who? game records without depending on method code."""
    grouped: dict[str, list[dict]] = {}
    for game in games:
        grouped.setdefault(game["strategy"], []).append(game)
    return {
        strategy: {
            "success_rate": mean(float(g["success"]) for g in items),
            "eig": mean(float(g["eig"]) for g in items),
            "redundant_qs": mean(float(g.get("redundant_qs", 0.0)) for g in items),
            "questions": mean(float(g.get("questions", 0.0)) for g in items),
        }
        for strategy, items in grouped.items()
    }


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
