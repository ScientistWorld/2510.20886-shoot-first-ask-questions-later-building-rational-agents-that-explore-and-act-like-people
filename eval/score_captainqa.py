from __future__ import annotations

import argparse
import json
import numpy as np
from pathlib import Path
from statistics import mean


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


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


AGGREGATE_METRICS = (
    "f1",
    "precision",
    "recall",
    "moves",
    "questions",
    "eig",
    "redundant_qs",
)


def aggregate(games: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for game in games:
        grouped.setdefault(game["captain"], []).append(game["metrics"])

    results = {}
    for captain, metrics_list in grouped.items():
        results[captain] = {
            metric: mean(float(item[metric]) for item in metrics_list)
            for metric in AGGREGATE_METRICS
            if metric in metrics_list[0]
        }
    return results


def _winner(a: dict, b: dict) -> float:
    if a["moves"] < b["moves"]:
        return 1.0
    if a["moves"] > b["moves"]:
        return 0.0
    if a["f1"] > b["f1"]:
        return 1.0
    if a["f1"] < b["f1"]:
        return 0.0
    return 0.5


def compute_win_rates(games: list[dict]) -> dict[str, float]:
    grouped: dict[tuple[str, int], dict[str, dict]] = {}
    captains = set()
    for game in games:
        key = (game["board_id"], int(game["seed"]))
        grouped.setdefault(key, {})[game["captain"]] = game["metrics"]
        captains.add(game["captain"])

    win_totals = {captain: 0.0 for captain in captains}
    comparisons = {captain: 0 for captain in captains}

    for matchup in grouped.values():
        captain_names = sorted(matchup)
        for i, captain_a in enumerate(captain_names):
            for captain_b in captain_names[i + 1 :]:
                result_a = _winner(matchup[captain_a], matchup[captain_b])
                result_b = 1.0 - result_a if result_a != 0.5 else 0.5
                win_totals[captain_a] += result_a
                win_totals[captain_b] += result_b
                comparisons[captain_a] += 1
                comparisons[captain_b] += 1

    return {
        captain: (win_totals[captain] / comparisons[captain] if comparisons[captain] else 0.0)
        for captain in sorted(captains)
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Raw results not found: {input_path}")

    with input_path.open() as handle:
        payload = json.load(handle)

    games = payload.get("games") or payload.get("results")
    if games is None:
        raise KeyError("Expected raw results to contain either 'games' or 'results'")
    for game in games:
        if "board_id" not in game and "board_idx" in game:
            game["board_id"] = f"B{int(game['board_idx']) + 1:02d}"

    aggregated = aggregate(games)
    win_rates = compute_win_rates(games)
    for captain, win_rate in win_rates.items():
        aggregated.setdefault(captain, {})["win_rate"] = win_rate

    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregated,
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
