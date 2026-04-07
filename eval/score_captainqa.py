from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate CaptainQA raw results.")
    parser.add_argument(
        "--input",
        default="/home/user/checkpoints/captainqa_results.json",
    )
    parser.add_argument(
        "--output",
        default="/home/user/scoring/scores.json",
    )
    return parser.parse_args()


def aggregate(games: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for game in games:
        grouped.setdefault(game["captain"], []).append(game["metrics"])

    results = {}
    for captain, metrics_list in grouped.items():
        metric_names = metrics_list[0].keys()
        results[captain] = {
            metric: mean(float(item[metric]) for item in metrics_list)
            for metric in metric_names
        }
    return results


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Raw results not found: {input_path}")

    with input_path.open() as handle:
        payload = json.load(handle)

    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregate(payload["games"]),
            }
        }
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(scores, handle, indent=2)

    print(f"Wrote scores to {output_path}")


if __name__ == "__main__":
    main()
