#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


TRAIN_BOARDS = {"B01", "B03", "B05", "B07", "B09", "B11", "B13", "B15", "B17"}
TRAIN_GUESSWHO_TARGETS = {0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 18, 20}
AGGREGATE_METRICS = (
    "f1",
    "precision",
    "recall",
    "moves",
    "questions",
    "eig",
    "redundant_qs",
)
LEGACY_SPOTTER_METHOD_NAMES = {
    "heuristic": "gpt4o_base",
    "oracle": "gpt4o_code",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the visible train slice.")
    parser.add_argument("--checkpoints-dir", default="/home/user/checkpoints")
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
        raise KeyError("Expected CaptainQA raw results to contain either 'games' or 'results'")

    sliced = []
    for game in games:
        board_id = _normalise_board_id(game)
        if board_id in TRAIN_BOARDS:
            copied = dict(game)
            copied["board_id"] = board_id
            sliced.append(copied)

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

    for captain, win_rate in compute_captain_win_rates(sliced).items():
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


def compute_captain_win_rates(games: list[dict]) -> dict[str, float]:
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


def aggregate_guesswho(input_path: Path) -> dict:
    with input_path.open() as handle:
        payload = json.load(handle)

    games = payload.get("games")
    if games is None:
        raise KeyError("Expected Guess Who? raw results to contain 'games'")

    sliced = [game for game in games if int(game["target_idx"]) in TRAIN_GUESSWHO_TARGETS]
    if not sliced:
        raise ValueError(
            f"No Guess Who? games matched train targets: {sorted(TRAIN_GUESSWHO_TARGETS)}"
        )

    grouped: dict[str, list[dict]] = {}
    for game in sliced:
        grouped.setdefault(game["strategy"], []).append(game)

    return {
        strategy: {
            "success_rate": mean(float(item["success"]) for item in items),
            "eig": mean(float(item["eig"]) for item in items),
        }
        for strategy, items in grouped.items()
    }


def _aggregate_spotter_predictions(predictions: list[dict], boards: set[str]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for item in predictions:
        board_id = str(item.get("board_id"))
        if board_id not in boards:
            continue
        strategy = item.get("strategy")
        if not strategy:
            raise KeyError("SpotterQA prediction record is missing 'strategy'")
        grouped.setdefault(strategy, []).append(item)

    if not grouped:
        raise ValueError(f"No SpotterQA predictions matched train boards: {sorted(boards)}")

    results = {}
    for strategy, items in grouped.items():
        correct = 0
        for item in items:
            if "correct" in item:
                correct += int(bool(item["correct"]))
            else:
                correct += int(item["predicted"] == item["true_answer"])
        method_name = LEGACY_SPOTTER_METHOD_NAMES.get(strategy, strategy)
        results[method_name] = {"accuracy": correct / len(items)}
    return results


def _aggregate_legacy_spotter(payload: dict, boards: set[str]) -> dict:
    from eval.run_spotterqa import generate_spotterqa_examples, heuristic_answer, oracle_answer
    import numpy as np

    n_boards = int(payload.get("n_boards", 18))
    examples = generate_spotterqa_examples(n_boards=n_boards)
    sliced = [example for example in examples if example["board_id"] in boards]
    if not sliced:
        raise ValueError(f"No SpotterQA examples matched train boards: {sorted(boards)}")

    available_strategies = {row.get("strategy") for row in payload.get("results", []) if isinstance(row, dict)}
    strategy_fns = {
        "gpt4o_code": oracle_answer,
        "gpt4o_base": heuristic_answer,
    }
    results = {}
    for method_name, strategy_fn in strategy_fns.items():
        legacy_name = "oracle" if method_name == "gpt4o_code" else "heuristic"
        if available_strategies and legacy_name not in available_strategies:
            continue
        correct = 0
        for item in sliced:
            full_board = np.asarray(item["full_board"])
            partial_board = np.asarray(item["partial_board"])
            predicted = strategy_fn(full_board, partial_board, item["question"])
            correct += int(predicted == item["true_answer"])
        results[method_name] = {"accuracy": correct / len(sliced)}
    return results


def aggregate_spotterqa(input_path: Path) -> dict:
    with input_path.open() as handle:
        payload = json.load(handle)

    predictions = payload.get("predictions")
    if isinstance(predictions, list) and predictions and isinstance(predictions[0], dict):
        return _aggregate_spotter_predictions(predictions, TRAIN_BOARDS)
    return _aggregate_legacy_spotter(payload, TRAIN_BOARDS)


def main() -> None:
    args = parse_args()
    checkpoints_dir = Path(args.checkpoints_dir)
    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregate_captainqa(checkpoints_dir / "captainqa_results.json"),
            },
            "spotterqa_accuracy": {
                "results": aggregate_spotterqa(checkpoints_dir / "spotterqa_results.json"),
            },
            "guesswho_success": {
                "results": aggregate_guesswho(checkpoints_dir / "guesswho_results.json"),
            },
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
