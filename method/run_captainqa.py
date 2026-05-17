#!/usr/bin/env python3
"""
Standalone CaptainQA runner for Collaborative Battleship reproduction.

Runs games with various Captain strategies and outputs results to scores.json.
Uses method/ for the Bayesian inference strategies and eval/ only for the
method-agnostic Battleship board/question definitions.

No model dependency required - all strategies are algorithmically defined.
"""
from __future__ import annotations

import json
import sys
import os
import numpy as np
import random
from pathlib import Path
from statistics import mean


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.battleship import Board, BoardGenerator, HIDDEN, WATER, BOARD_SIZE
from method.bayesian import build_particle_filter_from_revealed, ParticleFilter, DEFAULT_EPSILON
from method.captains import RandomCaptain, GreedyCaptain, LMCaptain, BayesQCaptain, BayesMCaptain, BayesQMCaptain, BayesQMDCaptain
from method.captains import parse_coordinate
from eval.questions import lookup_question_fn, QUESTION_BANK
from eval.models import extract_answer

MAX_QUESTIONS = 15
MAX_MOVES = 40


class StandaloneGame:
    """Single game instance with proper EIG computation."""

    def __init__(self, board: Board, captain, seed: int = 0):
        self.board = board
        self.captain = captain
        self.rng = random.Random(seed)
        random.seed(seed)
        np.random.seed(seed)

        # Game state
        self.revealed_board = board.get_hidden_board()
        self.history: list[tuple] = []  # (question, answer)
        self.moves_made: int = 0
        self.questions_asked: int = 0
        self.eig_values: list[float] = []
        self.game_over: bool = False
        self.won: bool = False
        self.turn_log: list[dict] = []

    def _compute_eig_for_question(self, question_text: str) -> float:
        """Compute EIG for a question using the particle filter."""
        q_fn = lookup_question_fn(question_text)
        if q_fn is None:
            return 0.0

        pf = build_particle_filter_from_revealed(
            self.revealed_board, self.history,
            n_particles=500, seed=42
        )
        try:
            return pf.compute_eig(q_fn, partial_board=self.revealed_board)
        except Exception:
            return 0.0

    def _oracle_answer(self, question_text: str) -> int:
        """Compute ground truth answer using the question function."""
        q_fn = lookup_question_fn(question_text)
        if q_fn is not None:
            try:
                return q_fn(self.board.get_full_board(), self.revealed_board)
            except Exception:
                pass

        # Fallback: check hidden tiles for unrevealed ships
        full = self.board.get_full_board()
        remaining_ships = (full != WATER) & (self.revealed_board == HIDDEN)

        # Check row/col/quadrant questions
        question_lower = question_text.lower()

        # Row question
        import re
        row_match = re.search(r"row\s+([a-h])", question_lower)
        if row_match:
            row = ord(row_match.group(1)) - ord('a')
            return int(remaining_ships[row, :].any())

        col_match = re.search(r"column\s+(\d)", question_lower)
        if col_match:
            col = int(col_match.group(1)) - 1
            return int(remaining_ships[:, col].any())

        if "upper" in question_lower and "left" in question_lower:
            return int(remaining_ships[:4, :4].any())
        if "upper" in question_lower and "right" in question_lower:
            return int(remaining_ships[:4, 4:].any())
        if "lower" in question_lower and "left" in question_lower:
            return int(remaining_ships[4:, :4].any())
        if "lower" in question_lower and "right" in question_lower:
            return int(remaining_ships[4:, 4:].any())

        # Default: check if any unrevealed ships remain
        return int(remaining_ships.any())

    def _all_ships_sunk(self) -> bool:
        """Check if all ships are sunk."""
        for ship in self.board.ships:
            if not ship.is_sunk(self.revealed_board):
                return False
        return True

    def play(self) -> dict:
        """Play the full game and return results."""
        while not self.game_over:
            if self.moves_made >= MAX_MOVES:
                self.game_over = True
                break

            decision = self.captain.decide(
                self.revealed_board.copy(),
                self.history.copy(),
                MAX_QUESTIONS - self.questions_asked,
                MAX_MOVES - self.moves_made,
            )

            if decision == "Question" and self.questions_asked < MAX_QUESTIONS:
                # Ask a question
                question_text = self.captain.ask_question(
                    self.revealed_board.copy(),
                    self.history.copy(),
                    MAX_QUESTIONS - self.questions_asked,
                    MAX_MOVES - self.moves_made,
                )

                if question_text:
                    # Compute EIG before getting the answer
                    eig = self._compute_eig_for_question(question_text)
                    self.eig_values.append(eig)

                    # Get oracle answer
                    answer = self._oracle_answer(question_text)
                    self.history.append((question_text, answer))

                    self.questions_asked += 1

                    self.turn_log.append({
                        "type": "question",
                        "question": question_text,
                        "eig": eig,
                    })
            else:
                # Make a move
                if self.moves_made < MAX_MOVES:
                    row, col = self.captain.choose_move(
                        self.revealed_board.copy(),
                        self.history.copy(),
                        MAX_QUESTIONS - self.questions_asked,
                        MAX_MOVES - self.moves_made,
                    )

                    # Execute the move
                    hit_val, was_hit = self.board.reveal_tile(row, col)
                    self.revealed_board[row, col] = hit_val
                    self.moves_made += 1

                    self.turn_log.append({
                        "type": "move",
                        "row": row,
                        "col": col,
                        "was_hit": was_hit,
                    })

                    if self._all_ships_sunk():
                        self.game_over = True
                        self.won = True

        # Compute metrics
        return self._compute_metrics()

    def _compute_metrics(self) -> dict:
        """Compute all game metrics."""
        # F1 score
        full_board = self.board.get_full_board()

        tp = ((full_board != WATER) & (self.revealed_board != HIDDEN)).sum()
        fp = ((full_board == WATER) & (self.revealed_board != HIDDEN)).sum()
        fn = ((full_board != WATER) & (self.revealed_board == HIDDEN)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        avg_eig = mean(self.eig_values) if self.eig_values else 0.0
        redundant = sum(1 for e in self.eig_values if e < 0.01) / len(self.eig_values) if self.eig_values else 0.0

        return {
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "moves": float(self.moves_made),
            "questions": float(self.questions_asked),
            "eig": float(avg_eig),
            "redundant_qs": float(redundant),
            "solved": float(self.won),
        }


def run_strategies(
    strategies: list[str],
    boards: list[Board],
    seeds: list[int],
    board_ids: list[str],
    output_path: str = "/home/user/checkpoints/captainqa_results.json",
) -> list[dict]:
    """Run all strategies across all boards/seeds."""
    strategy_map = {
        "random": RandomCaptain,
        "greedy": GreedyCaptain,
        "lm": LMCaptain,
        "bayes_q": BayesQCaptain,
        "bayes_m": BayesMCaptain,
        "bayes_qm": BayesQMCaptain,
        "bayes_qmd": BayesQMDCaptain,
    }

    all_results = []

    for strategy_name in strategies:
        if strategy_name not in strategy_map:
            print(f"Unknown strategy: {strategy_name}, skipping")
            continue

        CaptainClass = strategy_map[strategy_name]

        for board_idx, board in enumerate(boards):
            for seed_idx, seed in enumerate(seeds):
                print(f"  strategy={strategy_name} board={board_idx+1}/{len(boards)} seed={seed}", flush=True)

                captain = CaptainClass(model=None)
                board_id_str = board_ids[board_idx]
                if strategy_name == "bayes_m" and hasattr(captain, 'reset_cache'):
                    captain.reset_cache()

                game = StandaloneGame(board, captain, seed=seed)
                metrics = game.play()

                all_results.append({
                    "captain": strategy_name,
                    "board_id": board_id_str,
                    "board_idx": board_idx,
                    "seed": seed,
                    "metrics": metrics,
                    "turn_log": game.turn_log,
                })

    return all_results


def aggregate_results(results: list[dict]) -> dict:
    """Aggregate metrics across games by captain strategy."""
    by_captain: dict[str, list[dict]] = {}
    for r in results:
        by_captain.setdefault(r["captain"], []).append(r["metrics"])

    aggregated = {}
    for captain, metrics_list in by_captain.items():
        n = len(metrics_list)
        aggregated[captain] = {}
        for key in ["f1", "precision", "recall", "moves", "questions", "eig", "redundant_qs"]:
            vals = [m[key] for m in metrics_list if key in m]
            aggregated[captain][key] = round(mean(vals), 4) if vals else 0.0

    return aggregated


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--captains",
        nargs="+",
        default=["random", "greedy", "bayes_qm", "bayes_qmd"],
        help=(
            "Captain strategies to run. The offline default omits bayes_m because "
            "the paper's Bayes-M ablation inherits LM question/decision policies, "
            "while the local no-LM fallback uses template questions."
        ),
    )
    parser.add_argument("--boards", nargs="+", default=[f"B{i:02d}" for i in range(1, 19)])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", default="/home/user/checkpoints/captainqa_results.json")
    args = parser.parse_args()

    print("Generating boards...", flush=True)
    boards = []
    for board_id in args.boards:
        # Map board_id to seed
        seed = int(board_id[1:]) * 1000 + 42
        board = BoardGenerator.generate(seed=seed)
        boards.append(board)

    print(f"Running {len(args.captains)} strategies x {len(boards)} boards x {len(args.seeds)} seeds = {len(args.captains) * len(boards) * len(args.seeds)} games",
          flush=True)

    results = run_strategies(args.captains, boards, args.seeds, args.boards, args.output)

    # Save raw results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({
            "strategies": args.captains,
            "boards": args.boards,
            "seeds": args.seeds,
            "results": results,
        }, f, indent=2, cls=NumpyEncoder)

    # Aggregate and write scores
    aggregated = aggregate_results(results)

    scores = {
        "experiments": {
            "captainqa_overall": {
                "results": aggregated,
            }
        }
    }

    scores_path = "/home/user/scoring/scores.json"
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2, cls=NumpyEncoder)

    print(f"\nResults saved to {args.output}")
    print(f"Scores written to {scores_path}")

    # Print summary
    print("\n=== Aggregated Results ===")
    for captain, metrics in sorted(aggregated.items()):
        print(f"{captain}: F1={metrics['f1']:.3f}, EIG={metrics['eig']:.3f}, moves={metrics['moves']:.1f}, questions={metrics['questions']:.1f}")


if __name__ == "__main__":
    main()
