#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


TRAIN_BOARDS = {"B01", "B03", "B05", "B07", "B09", "B11", "B13", "B15", "B17"}
AGGREGATE_METRICS = (
    "f1",
    "precision",
    "recall",
    "moves",
    "questions",
    "eig",
    "redundant_qs",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the visible train slice.")
    parser.add_argument("--input", default="/home/user/checkpoints/captainqa_results.json")
    parser.add_argument("--output", default="/home/user/scoring/scores_train.json")
    return parser.parse_args()


def _normalise_board_id(game: dict) -> str:
    if "board_id" in game:
        return str(game["board_id"])
    if "board_idx" in game:
        return f"B{int(game['board_idx']) + 1:02d}"
    raise KeyError("CaptainQA game record is missing board_id/board_idx")


def aggregate_captainqa(input_path: Path) -> dict:
    with input_path.open() as handle:
        payload = json.load(handle)

    games = payload.get("games") or payload.get("results")
    if games is None:
        raise KeyError("Expected raw results to contain either 'games' or 'results'")

    sliced = []
    for game in games:
        board_id = _normalise_board_id(game)
        if board_id in TRAIN_BOARDS:
            game = dict(game)
            game["board_id"] = board_id
            sliced.append(game)

    if not sliced:
        raise ValueError(f"No CaptainQA games matched train boards: {sorted(TRAIN_BOARDS)}")

    grouped: dict[str, list[dict]] = {}
    for game in sliced:
        grouped.setdefault(game["captain"], []).append(game["metrics"])

    results = {}
    for captain, metrics_list in grouped.items():
        results[captain] = {
            metric: mean(float(item[metric]) for item in metrics_list)
            for metric in AGGREGATE_METRICS
            if metric in metrics_list[0]
        }

    win_rates = compute_win_rates(sliced)
    for captain, win_rate in win_rates.items():
        results.setdefault(captain, {})["win_rate"] = win_rate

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


def aggregate_spotterqa(input_path: Path) -> dict | None:
    if not input_path.exists():
        return None

    with input_path.open() as handle:
        payload = json.load(handle)

    method_name = {
        "heuristic": "gpt4o_base",
        "oracle": "gpt4o_code",
    }
    results = {}
    for row in payload.get("results", []):
        key = method_name.get(row["strategy"], row["strategy"])
        results[key] = {"accuracy": float(row["accuracy"])}

    return results or None


def main() -> None:
    args = parse_args()
    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregate_captainqa(Path(args.input)),
            }
        }
    }

    # Note: SpotterQA results are intentionally NOT included in train/test splits
    # because they are fixed evaluations on the same questions for all conditions.
    # They belong in the main scores.json instead.

    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregate_captainqa(Path(args.input)),
            }
        }
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(scores, handle, indent=2)
        handle.write("\n")

    print(f"Wrote train scores to {output_path}")


if __name__ == "__main__":
    main()
