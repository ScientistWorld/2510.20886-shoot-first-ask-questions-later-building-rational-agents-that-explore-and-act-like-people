#!/usr/bin/env python3
"""
Score SpotterQA results into scoring/scores.json format.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Score SpotterQA results.")
    parser.add_argument("--input", default="/home/user/checkpoints/spotterqa_results.json")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    with input_path.open() as f:
        data = json.load(f)

    method_name = {
        "heuristic": "gpt4o_base",
        "oracle": "gpt4o_code",
    }
    results = {}
    for r in data["results"]:
        key = method_name.get(r["strategy"], r["strategy"])
        results[key] = {"accuracy": r["accuracy"]}

    spotterqa_results = {
        "spotterqa_accuracy": {
            "results": results,
        }
    }

    # Load existing scores.json if it exists, merge experiments
    output_path = Path(args.output)
    existing = {}
    if output_path.exists():
        try:
            with output_path.open() as f:
                existing = json.load(f)
        except Exception:
            pass

    # Merge experiments (don't overwrite existing, just add)
    if "experiments" not in existing:
        existing["experiments"] = {}
    existing["experiments"].update(spotterqa_results)

    with output_path.open("w") as f:
        json.dump(existing, f, indent=2)

    print(f"Wrote scores to {output_path}")
    print(f"Experiments now: {list(existing['experiments'].keys())}")


if __name__ == "__main__":
    main()
