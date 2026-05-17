#!/usr/bin/env python3
"""
Score SpotterQA results into scoring/scores.json format.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from statistics import mean


def _balanced_accuracy_from_predictions(predictions: list[dict]) -> float:
    class_correct = {0: 0, 1: 0}
    class_total = {0: 0, 1: 0}
    for item in predictions:
        gold = int(item["true_answer"])
        pred = int(item["predicted"])
        class_total[gold] += 1
        class_correct[gold] += int(pred == gold)
    if not all(class_total.values()):
        raise ValueError("SpotterQA scoring requires both yes and no labels for balanced_accuracy")
    return mean(class_correct[label] / class_total[label] for label in (0, 1))


def _legacy_predictions(strategy: str, n_boards: int) -> list[dict]:
    """Replay legacy aggregate-only SpotterQA artifacts into per-example labels."""
    import numpy as np

    from eval.run_spotterqa import (
        generate_spotterqa_examples,
        heuristic_answer,
        oracle_answer,
    )

    strategy_fns = {
        "heuristic": heuristic_answer,
        "oracle": oracle_answer,
    }
    if strategy not in strategy_fns:
        raise ValueError(f"Cannot compute balanced_accuracy for unknown strategy {strategy!r}")

    answer_fn = strategy_fns[strategy]
    predictions = []
    for example in generate_spotterqa_examples(n_boards=n_boards):
        full_board = np.array(example["full_board"])
        partial_board = np.array(example["partial_board"])
        predicted = answer_fn(full_board, partial_board, example["question"])
        predictions.append({
            "true_answer": int(example["true_answer"]),
            "predicted": int(predicted),
        })
    return predictions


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
    prediction_groups = {}
    for prediction in data.get("predictions", []):
        prediction_groups.setdefault(prediction["strategy"], []).append(prediction)

    for r in data["results"]:
        strategy = r["strategy"]
        key = method_name.get(strategy, strategy)
        predictions = prediction_groups.get(strategy)
        if predictions is None:
            predictions = _legacy_predictions(strategy, int(data.get("n_boards", 18)))
        results[key] = {
            "accuracy": r["accuracy"],
            "balanced_accuracy": _balanced_accuracy_from_predictions(predictions),
        }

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
