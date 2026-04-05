"""
Evaluation code for Collaborative Battleship.

This module provides the evaluation logic for the Battleship game,
computing metrics like F1 score, EIG, win rate, etc.
"""

from __future__ import annotations

import json
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path

# Import game components
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from method.battleship import Board, BoardGenerator, HIDDEN, WATER
from method.bayesian import build_particle_filter_from_revealed
from method.captain import (
    CaptainAgent, RandomCaptain, GreedyCaptain, LMCaptain,
    BayesQCaptain, BayesMCaptain, BayesQMCaptain, BayesQMDCaptain,
)
from method.spotter import oracle_spotter
from method.game import Game, compute_metrics, run_games, aggregate_results


CAPTAIN_STRATEGIES = {
    "random": RandomCaptain,
    "greedy": GreedyCaptain,
    "lm": LMCaptain,
    "bayes_q": BayesQCaptain,
    "bayes_m": BayesMCaptain,
    "bayes_qm": BayesQMCaptain,
    "bayes_qmd": BayesQMDCaptain,
}


def compute_eig_for_questions(
    questions: List[str],
    revealed_board: np.ndarray,
    history: List[tuple],
    true_board: np.ndarray,
    epsilon: float = 0.1,
    n_particles: int = 500,
) -> List[float]:
    """
    Compute EIG for each question in a list.
    """
    pf = build_particle_filter_from_revealed(
        revealed_board, history, epsilon=epsilon,
        n_particles=n_particles, seed=42
    )

    eig_values = []
    for question, _ in questions:
        # Convert question to a function
        q_fn = question_to_function(question, revealed_board)
        if q_fn is not None:
            try:
                eig = pf.compute_eig(q_fn)
                eig_values.append(eig)
            except Exception:
                eig_values.append(0.0)
        else:
            eig_values.append(0.0)

    return eig_values


def question_to_function(question: str, revealed_board: np.ndarray):
    """
    Convert a question string to a boolean function.
    Returns a function that takes a full board and returns 1 or 0.
    """
    import re

    question_lower = question.lower()

    # Row question
    row_match = re.search(r"row\s+([a-h])", question_lower)
    if row_match:
        row = ord(row_match.group(1)) - ord('a')
        return lambda b, r=row: int(np.any(b[r, :] != WATER))

    # Column question
    col_match = re.search(r"column\s+(\d)", question_lower)
    if col_match:
        col = int(col_match.group(1)) - 1
        return lambda b, c=col: int(np.any(b[:, c] != WATER))

    # Coordinate question
    coord_match = re.search(r"([a-h])(\d)", question_lower)
    if coord_match:
        row = ord(coord_match.group(1)) - ord('a')
        col = int(coord_match.group(2)) - 1
        return lambda b, r=row, c=col: 1 if b[r, c] != WATER else 0

    # Quadrant questions
    half = 8 // 2
    if "upper" in question_lower and "left" in question_lower:
        return lambda b: int(np.any(b[:half, :half] != WATER))
    if "upper" in question_lower and "right" in question_lower:
        return lambda b: int(np.any(b[:half, half:] != WATER))
    if "lower" in question_lower and "left" in question_lower:
        return lambda b: int(np.any(b[half:, :half] != WATER))
    if "lower" in question_lower and "right" in question_lower:
        return lambda b: int(np.any(b[half:, half:] != WATER))

    # Ship existence
    if "ship" in question_lower:
        return lambda b: int(np.any(b != WATER))

    # Default
    return lambda b: 1


def evaluate_captain_strategy(
    strategy_name: str,
    model: Any = None,
    n_games: int = 54,
    n_boards: int = 18,
    seed: int = 42,
    **captain_kwargs,
) -> Dict[str, float]:
    """
    Evaluate a captain strategy over multiple games.

    Args:
        strategy_name: One of the CAPTAIN_STRATEGIES keys
        model: LLM model instance (for LM-based strategies)
        n_games: Number of games to play
        n_boards: Number of unique boards
        seed: Random seed

    Returns:
        Dictionary of aggregated metrics
    """
    if strategy_name not in CAPTAIN_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    captain_class = CAPTAIN_STRATEGIES[strategy_name]

    # Create captains - pass model for LM-based strategies
    if strategy_name in ("lm", "bayes_q", "bayes_m", "bayes_qm", "bayes_qmd"):
        captain_kwargs["model"] = model

    results = run_games(
        captain_class=captain_class,
        spotter_oracle=True,
        n_games=n_games,
        n_boards=n_boards,
        seed=seed,
        **captain_kwargs,
    )

    return aggregate_results(results)


def evaluate_spotter_accuracy(
    model: Any,
    strategy: str,
    questions_data: List[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Evaluate spotter accuracy on a set of question-answer pairs.

    Args:
        model: LLM model instance
        strategy: Spotter strategy ("direct", "cot", "code", "cot_code")
        questions_data: List of dicts with "full_board", "partial_board", "question", "answer"

    Returns:
        Dictionary with accuracy metrics
    """
    from method.spotter import SpotterAgent

    spotter = SpotterAgent(model, strategy=strategy)

    correct = 0
    total = 0
    results = []

    for item in questions_data:
        predicted = spotter.answer(
            item["full_board"],
            item["partial_board"],
            item["question"],
        )
        gold = item["answer"]
        is_correct = (predicted == gold)
        correct += int(is_correct)
        total += 1
        results.append({
            "question": item["question"],
            "predicted": predicted,
            "gold": gold,
            "correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }


def write_scores(
    results: Dict[str, Dict[str, float]],
    output_path: str = "/home/user/scoring/scores.json",
):
    """Write scores to the standard output format."""
    output = {"experiments": {}}
    for exp_name, metrics in results.items():
        output["experiments"][exp_name] = {"results": {}}
        for method_name, method_metrics in metrics.items():
            output["experiments"][exp_name]["results"][method_name] = method_metrics

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Scores written to {output_path}")
    return output


def load_reference() -> Dict[str, Any]:
    """Load the reference scores."""
    ref_path = Path("/home/user/scoring/reference.json")
    if ref_path.exists():
        with open(ref_path) as f:
            return json.load(f)
    return {}
