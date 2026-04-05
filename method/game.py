"""
Collaborative Battleship: Game Loop

This module implements the full game loop for the Collaborative Battleship
game, including turn management, scoring, and replay logging.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import random

from method.battleship import Board, BoardGenerator, HIDDEN, WATER
from method.spotter import SpotterAgent, oracle_spotter
from method.captain import CaptainAgent


MAX_QUESTIONS = 15
MAX_MOVES = 40


class GameState:
    """Tracks the state of a game."""

    def __init__(self, board: Board):
        self.board = board
        self.revealed_board = board.get_hidden_board()  # Start all hidden
        self.history: List[Tuple[str, int]] = []  # (question, answer)
        self.moves: List[Tuple[int, int, bool]] = []  # (row, col, was_hit)
        self.questions_asked: int = 0
        self.moves_made: int = 0
        self.sunk_ships: List[str] = []
        self.game_over: bool = False
        self.won: bool = False

    @property
    def questions_remaining(self) -> int:
        return MAX_QUESTIONS - self.questions_asked

    @property
    def moves_remaining(self) -> int:
        return MAX_MOVES - self.moves_made

    def all_ships_sunk(self) -> bool:
        """Check if all ships have been sunk."""
        for ship in self.board.ships:
            if not ship.is_sunk(self.revealed_board):
                return False
        return True

    def make_move(self, row: int, col: int) -> Tuple[bool, Optional[str]]:
        """
        Make a move at (row, col). Returns (was_hit, sunk_ship_name).
        """
        if self.game_over:
            return False, None

        if self.revealed_board[row, col] != HIDDEN:
            # Already revealed
            return False, None

        hit_val, was_hit = self.board.reveal_tile(row, col)
        self.revealed_board[row, col] = hit_val
        self.moves.append((row, col, was_hit))
        self.moves_made += 1

        sunk_ship = None
        if was_hit:
            sunk = self.board.check_sunk(row, col, self.revealed_board)
            if sunk:
                sunk_ship = sunk.color
                self.sunk_ships.append(sunk.color)

        if self.all_ships_sunk():
            self.game_over = True
            self.won = True

        return was_hit, sunk_ship

    def ask_question(self, question: str, answer: int) -> None:
        """Record a question-answer pair."""
        self.history.append((question, answer))
        self.questions_asked += 1

    def check_game_over(self) -> None:
        """Check if the game should end."""
        if self.all_ships_sunk():
            self.game_over = True
            self.won = True
        elif self.moves_made >= MAX_MOVES:
            self.game_over = True
            self.won = False


def compute_metrics(state: GameState) -> Dict[str, float]:
    """
    Compute evaluation metrics for a game.

    Returns:
        F1 score, precision, recall, moves, questions, EIG, redundant_qs
    """
    # Compute precision and recall over the board as binary classification
    # Ship tiles = positive, water tiles = negative
    full_board = state.board.get_full_board()

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0

    for r in range(8):
        for c in range(8):
            is_ship = full_board[r, c] != WATER
            was_revealed = state.revealed_board[r, c] != HIDDEN

            if is_ship and was_revealed:
                true_positives += 1
            elif not is_ship and was_revealed:
                false_positives += 1
            elif is_ship and not was_revealed:
                false_negatives += 1
            else:
                true_negatives += 1

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    # Compute EIG for questions
    eig_values = []
    for question, answer in state.history:
        # Approximate EIG from the question
        # We use a heuristic: EIG is maximized when p_t ≈ 0.5
        # This is an approximation - in the real implementation we'd use the
        # particle filter to compute EIG
        eig_values.append(0.3)  # Placeholder

    avg_eig = np.mean(eig_values) if eig_values else 0.0

    # Redundant questions (EIG ≈ 0)
    redundant = sum(1 for e in eig_values if e < 0.01) / len(eig_values) if eig_values else 0.0

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "moves": state.moves_made,
        "questions": state.questions_asked,
        "eig": avg_eig,
        "redundant_qs": redundant,
        "won": float(state.won),
    }


class Game:
    """Manages a single game of Collaborative Battleship."""

    def __init__(
        self,
        board: Board,
        captain: CaptainAgent,
        spotter: SpotterAgent,
        use_oracle_spotter: bool = False,
    ):
        self.state = GameState(board)
        self.captain = captain
        self.spotter = spotter
        self.use_oracle_spotter = use_oracle_spotter

    def play_turn(self) -> Dict[str, Any]:
        """Play a single turn. Returns info about what happened."""
        if self.state.game_over:
            return {"action": "none", "game_over": True}

        # Decision: ask question or make move?
        decision = self.captain.decide(
            self.state.revealed_board.copy(),
            self.state.history.copy(),
            self.state.questions_remaining,
            self.state.moves_remaining,
        )

        if decision == "Question" and self.state.questions_remaining > 0:
            # Ask a question
            question = self.captain.ask_question(
                self.state.revealed_board.copy(),
                self.state.history.copy(),
                self.state.questions_remaining,
                self.state.moves_remaining,
            )

            # Get answer from spotter
            if self.use_oracle_spotter:
                from method.spotter import oracle_spotter
                answer = oracle_spotter(
                    self.state.board.get_full_board(),
                    self.state.revealed_board,
                    question,
                )
            else:
                answer = self.spotter.answer(
                    self.state.board.get_full_board(),
                    self.state.revealed_board.copy(),
                    question,
                )

            self.state.ask_question(question, answer)
            return {"action": "question", "question": question, "answer": answer}

        else:
            # Make a move
            if self.state.moves_remaining <= 0:
                self.state.check_game_over()
                return {"action": "none", "game_over": True}

            row, col = self.captain.choose_move(
                self.state.revealed_board.copy(),
                self.state.history.copy(),
                self.state.questions_remaining,
                self.state.moves_remaining,
            )

            was_hit, sunk_ship = self.state.make_move(row, col)
            self.state.check_game_over()

            return {
                "action": "move",
                "row": row,
                "col": col,
                "was_hit": was_hit,
                "sunk_ship": sunk_ship,
                "game_over": self.state.game_over,
                "won": self.state.won,
            }

    def play_full_game(self) -> Dict[str, Any]:
        """Play the full game to completion."""
        turn_count = 0
        history = []

        while not self.state.game_over and turn_count < MAX_QUESTIONS + MAX_MOVES:
            turn_result = self.play_turn()
            history.append(turn_result)
            turn_count += 1

            if turn_count >= MAX_QUESTIONS + MAX_MOVES:
                self.state.check_game_over()
                break

        metrics = compute_metrics(self.state)
        return {
            "metrics": metrics,
            "turn_history": history,
            "turn_count": turn_count,
            "game_over": self.state.game_over,
            "won": self.state.won,
        }


def run_games(
    captain_class,
    spotter_oracle: bool = True,
    n_games: int = 54,
    n_boards: int = 18,
    seed: int = 42,
    **captain_kwargs,
) -> List[Dict[str, Any]]:
    """
    Run multiple games with the same captain strategy.

    Args:
        captain_class: Captain class to instantiate
        spotter_oracle: If True, use oracle spotter (ground truth answers)
        n_games: Total number of games
        n_boards: Number of unique boards
        seed: Random seed
        **captain_kwargs: Additional args for captain constructor

    Returns:
        List of game results
    """
    random.seed(seed)
    np.random.seed(seed)

    results = []

    # Use fixed boards for reproducibility
    boards = []
    for i in range(n_boards):
        board = BoardGenerator.generate(seed=seed + i * 1000)
        boards.append(board)

    for game_idx in range(n_games):
        board_idx = game_idx % n_boards
        board = boards[board_idx]
        game_seed = seed + game_idx * 31337

        random.seed(game_seed)
        np.random.seed(game_seed)

        # Create captain (pass model if needed)
        captain = captain_class(**captain_kwargs)
        game = Game(board, captain, None, use_oracle_spotter=spotter_oracle)
        result = game.play_full_game()
        result["board_idx"] = board_idx
        result["game_idx"] = game_idx
        results.append(result)

    return results


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate metrics across multiple games."""
    if not results:
        return {}

    all_metrics = [r["metrics"] for r in results]
    agg = {}
    for key in ["f1", "precision", "recall", "moves", "questions", "eig", "redundant_qs", "won"]:
        vals = [m[key] for m in all_metrics if key in m]
        if vals:
            agg[f"mean_{key}"] = np.mean(vals)
            agg[f"std_{key}"] = np.std(vals)
            agg[f"n_{key}"] = len(vals)

    return agg
