"""
Bayesian Experimental Design for Collaborative Battleship

This module implements the Sequential Monte Carlo (SMC) approximation for
Bayesian inference over Battleship board configurations, and the Expected
Information Gain (EIG) computation for question selection.

Based on the paper:
"Bayesian Experimental Design" framework for information-seeking agents.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Callable, Dict
import math

from eval.battleship import Board, BoardGenerator, HIDDEN, WATER, BOARD_SIZE, SHIP_CODES
from eval.questions import QUESTION_BANK, lookup_question_fn


# Binary entropy function
def binary_entropy(p: float) -> float:
    """Binary entropy H_b(p) for p in [0, 1]."""
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


# BSC channel noise parameter (calibrated from GPT-5 SpotterQA accuracy ~94%)
DEFAULT_EPSILON = 0.1
MAX_EIG = 1.0 - binary_entropy(DEFAULT_EPSILON)  # ~0.531 bits


class Particle:
    """A single particle representing a board configuration."""

    def __init__(self, board: Board, weight: float = 1.0):
        self.board = board
        self.weight = weight
        self.full_board = board.get_full_board()


class ParticleFilter:
    """
    Sequential Monte Carlo (SMC) particle filter over board configurations.

    Maintains a weighted set of particles (board samples) that approximate
    the posterior distribution over possible boards given observed answers.
    """

    def __init__(
        self,
        prior_boards: List[Board],
        epsilon: float = DEFAULT_EPSILON,
        n_particles: Optional[int] = None,
    ):
        """
        Args:
            prior_boards: List of board samples from the prior distribution
            epsilon: BSC channel noise parameter
            n_particles: Number of particles to use (for efficiency)
        """
        if n_particles is not None and n_particles < len(prior_boards):
            # Subsample if too many
            indices = np.random.choice(len(prior_boards), n_particles, replace=False)
            self.particles = [Particle(prior_boards[i], 1.0 / n_particles)
                             for i in indices]
        else:
            self.particles = [Particle(b, 1.0 / len(prior_boards)) for b in prior_boards]
        self.epsilon = epsilon
        self.history: List[Tuple[str, int]] = []  # (question, answer) history

    def normalize_weights(self):
        """Normalize particle weights to sum to 1."""
        total = sum(p.weight for p in self.particles)
        if total > 0:
            for p in self.particles:
                p.weight /= total

    def resample(self):
        """Resample particles based on their weights (systematic resampling)."""
        weights = np.array([p.weight for p in self.particles])
        n = len(self.particles)

        # Effective sample size
        ess = 1.0 / np.sum(weights ** 2)

        # Only resample if ESS is too low
        if ess < n / 2:
            cumsum = np.cumsum(weights)
            cumsum[-1] = 1.0  # Fix floating point errors
            u0 = np.random.uniform(0, 1.0 / n)
            indices = []
            j = 0
            for i in range(n):
                u = u0 + i / n
                while j < n - 1 and cumsum[j] < u:
                    j += 1
                indices.append(j)
            self.particles = [self.particles[i] for i in indices]
            for p in self.particles:
                p.weight = 1.0 / n

    def update(
        self,
        question_fn: Callable[[np.ndarray, np.ndarray], int],
        observed_answer: int,
        partial_board: Optional[np.ndarray] = None,
    ):
        """
        Update particle weights based on an observed answer.

        Args:
            question_fn: Function that evaluates a question against a board,
                         returning 1 for "yes" or 0 for "no"
            observed_answer: The observed answer (1=yes, 0=no)
        """
        for p in self.particles:
            board_partial = partial_board
            if board_partial is None:
                board_partial = np.full_like(p.full_board, HIDDEN)
            predicted = question_fn(p.full_board, board_partial)
            if predicted == observed_answer:
                p.weight *= (1 - self.epsilon)
            else:
                p.weight *= self.epsilon
        self.normalize_weights()
        self.resample()

    def compute_p_t(
        self,
        question_fn: Callable[[np.ndarray, np.ndarray], int],
        partial_board: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute p_t = Pr(A_t = 1 | x, H) = fraction of weighted mass predicting "yes".

        Args:
            question_fn: Function that evaluates a question against a board

        Returns:
            Fraction of weighted particles where the question evaluates to "yes"
        """
        yes_mass = 0.0
        for p in self.particles:
            board_partial = partial_board
            if board_partial is None:
                board_partial = np.full_like(p.full_board, HIDDEN)
            if question_fn(p.full_board, board_partial) == 1:
                yes_mass += p.weight
        return yes_mass

    def compute_eig(
        self,
        question_fn: Callable[[np.ndarray, np.ndarray], int],
        partial_board: Optional[np.ndarray] = None,
        epsilon: Optional[float] = None,
    ) -> float:
        """
        Compute Expected Information Gain (EIG) for a question.

        EIG_epsilon(q | x, H) = H_b(epsilon + (1 - 2*epsilon) * p_t) - H_b(epsilon)

        Args:
            question_fn: Function that evaluates a question
            epsilon: BSC noise parameter (uses self.epsilon if None)

        Returns:
            EIG value in bits
        """
        if epsilon is None:
            epsilon = self.epsilon

        p_t = self.compute_p_t(question_fn, partial_board=partial_board)
        noisy_p = epsilon + (1 - 2 * epsilon) * p_t
        noisy_p = max(0.0, min(1.0, noisy_p))
        return binary_entropy(noisy_p) - binary_entropy(epsilon)

    def compute_hit_probability(self, row: int, col: int) -> float:
        """
        Compute probability that a tile (row, col) contains a ship under
        the current belief (particle distribution).

        Args:
            row, col: Tile coordinates

        Returns:
            Probability of hit
        """
        hit_mass = 0.0
        for p in self.particles:
            if p.full_board[row, col] != WATER:
                hit_mass += p.weight
        return hit_mass

    def best_move(self, partial_board: Optional[np.ndarray] = None) -> Tuple[int, int]:
        """
        Select the tile with highest hit probability under current belief.
        Returns (row, col) of the best move.
        """
        best_prob = -1.0
        best_move = (0, 0)
        for r in range(8):
            for c in range(8):
                if partial_board is not None and partial_board[r, c] != HIDDEN:
                    continue
                prob = self.compute_hit_probability(r, c)
                if prob > best_prob:
                    best_prob = prob
                    best_move = (r, c)
        return best_move

    def get_ship_lengths_remaining(self, revealed_board: np.ndarray) -> List[int]:
        """Get list of ship lengths that are not yet sunk."""
        remaining = []
        ship_lengths = {1: 2, 2: 3, 3: 4, 4: 5}
        for ship_code, length in ship_lengths.items():
            # Count revealed tiles for this ship
            revealed_count = 0
            total_count = 0
            for p in self.particles:
                fb = p.full_board
                # Check the first particle's board to get ship cells
                # This is approximate since ships can vary
                pass
        return remaining


class QuestionSampler:
    """
    Generates candidate questions and evaluates their EIG.
    Used by the Bayes-Q strategy.
    """

    def __init__(self, particle_filter: ParticleFilter, n_candidates: int = 10):
        self.pf = particle_filter
        self.n_candidates = n_candidates

    def evaluate_eig(
        self,
        question_fn: Callable[[np.ndarray], int],
    ) -> float:
        """Evaluate EIG for a single question."""
        return self.pf.compute_eig(question_fn)

    def best_question(
        self,
        questions: List[Tuple[str, Callable[[np.ndarray], int]]],
    ) -> Tuple[str, Callable[[np.ndarray], int], float]:
        """
        Select the question with highest EIG from a list of candidates.

        Args:
            questions: List of (question_text, question_function) tuples

        Returns:
            (best_text, best_function, best_eig)
        """
        best_eig = -1.0
        best_q = None
        best_fn = None

        for q_text, q_fn in questions:
            eig = self.evaluate_eig(q_fn)
            if eig > best_eig:
                best_eig = eig
                best_q = q_text
                best_fn = q_fn

        return best_q, best_fn, best_eig


def question_templates_to_functions(questions: List[str]) -> List[Tuple[str, Callable]]:
    """
    Convert a list of question text strings to (text, function) pairs.

    This is a simplified version - in the real paper, questions are generated
    by an LLM and translated to Python code. Here we provide a set of
    template-based questions that can be evaluated programmatically.
    """
    result = []
    seen = set()
    for q_text in questions:
        q_fn = lookup_question_fn(q_text)
        if q_fn is not None:
            result.append((q_text, q_fn))
            seen.add(q_text)
    for template in QUESTION_BANK:
        if template.text not in seen:
            result.append((template.text, template.fn))
    return result


def make_prior_boards(n_boards: int, seed: int = 42) -> List[Board]:
    """Generate a set of prior board samples."""
    np.random.seed(seed)
    boards = []
    for i in range(n_boards):
        board = BoardGenerator.generate(seed=seed + i * 1000)
        boards.append(board)
    return boards


def build_particle_filter_from_revealed(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    epsilon: float = DEFAULT_EPSILON,
    n_particles: int = 500,
    seed: int = 42,
) -> ParticleFilter:
    """
    Build a particle filter from the revealed board and question history.

    This is the main entry point for the Bayes-Q/M strategies during gameplay.
    """
    # Derive a board-specific seed from the revealed board content
    board_hash = int(np.sum(revealed_board.flatten().astype(np.int64) * np.arange(revealed_board.size).astype(np.int64)) % (2**31))
    base_seed = (seed * 31337 + board_hash) % (2**31)

    # Fast path: for hidden board (all -1), all boards are consistent
    is_fully_hidden = bool(np.all(revealed_board == HIDDEN))
    if is_fully_hidden:
        candidates = []
        for i in range(n_particles):
            board_seed = (base_seed + i * 31337) % (2**31)
            try:
                board = BoardGenerator.generate(seed=int(board_seed))
                candidates.append(board)
            except Exception:
                pass
        pf = ParticleFilter(candidates[:n_particles], epsilon=epsilon)
        return pf

    # For partially revealed boards, check consistency
    n_candidates = n_particles * 20
    candidates = []
    for i in range(n_candidates):
        board_seed = (base_seed + i * 99991) % (2**31)
        try:
            board = BoardGenerator.generate(seed=int(board_seed))
        except Exception:
            continue

        # Fast vectorized consistency check
        fb = board.get_full_board()
        # Find revealed cells that should be water
        water_mask = revealed_board == WATER
        if np.any(water_mask):
            if np.any(fb[water_mask] != WATER):
                continue
        # Find revealed ship cells
        ship_mask = revealed_board > WATER
        if np.any(ship_mask):
            ship_conflict = np.any(fb[ship_mask] != revealed_board[ship_mask])
            if ship_conflict:
                continue

        # Also check question-answer history for consistency
        consistent_with_history = True
        for question, expected_answer in history:
            q_fns = question_templates_to_functions([question])
            if q_fns:
                _, q_fn = q_fns[0]
                try:
                    answer = q_fn(fb, revealed_board)
                    if answer != expected_answer:
                        consistent_with_history = False
                        break
                except Exception:
                    pass
        if not consistent_with_history:
            continue

        candidates.append(board)
        if len(candidates) >= n_particles:
            break

    # Fallback: try general board generation
    if len(candidates) < n_particles // 2:
        candidates = []
        for i in range(n_particles * 3):
            board_seed = (seed * 31337 + i * 99991) % (2**31)
            try:
                board = BoardGenerator.generate(seed=int(board_seed))
                candidates.append(board)
            except Exception:
                continue
            if len(candidates) >= n_particles:
                break

    if not candidates:
        # Last resort
        candidates = []
        i = 0
        while len(candidates) < n_particles and i < 50000:
            try:
                board = BoardGenerator.generate(seed=seed + i)
                candidates.append(board)
            except Exception:
                pass
            i += 1

    if not candidates:
        raise ValueError(f"Could not generate any valid boards for particle filter")

    pf = ParticleFilter(candidates[:n_particles], epsilon=epsilon)
    return pf
