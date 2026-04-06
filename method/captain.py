"""
Captain Agent for Collaborative Battleship.

The Captain must decide between asking questions (exploration) and
making shots (exploitation). This module implements various strategies:
- Random: Random moves
- Greedy: Move to tile with highest posterior hit probability
- LM: Pure language model strategy
- Bayes-Q: Bayesian question selection (maximize EIG)
- Bayes-M: Bayesian move selection
- Bayes-QM: Combined Bayes-Q and Bayes-M
- Bayes-QMD: Full Bayesian with one-step lookahead decision
"""

from __future__ import annotations

import re
import math
import numpy as np
import random
from typing import Optional, Tuple, List, Dict, Any, Callable

from method.battleship import Board, HIDDEN, WATER, board_to_numpy_repr
from method.bayesian import (
    ParticleFilter, build_particle_filter_from_revealed,
    question_templates_to_functions, MAX_EIG, DEFAULT_EPSILON,
)
from method.models import extract_answer


GAME_SETUP_PROMPT = """You are playing the board game Battleship. In this variant, pairs of players collaborate as a team to find the location of ships on the board.

Each player is assigned to one of two roles: the 'Captain' or the 'Spotter'.

The Captain's role is to decide when and where to reveal tiles on the board. On each turn, the Captain can ask the Spotter a question about the board, or make a move by guessing a tile that they think contains a ship.

The Spotter's role is to provide the Captain with information about the hidden tiles. The Spotter has full visibility of the board, but can only answer the Captain's questions with 'Yes' or 'No'.

The board is an 8x8 grid, with lettered rows A, B, C, D, E, F, G, H and numbered columns 1, 2, 3, 4, 5, 6, 7, 8.
Coordinates are specified as a row, column pair. For example, C2 is the tile in row C, column 2.
Ships are oriented either horizontally or vertically and range from 2 to 5 tiles in length.
"""


def build_captain_board_prompt(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    questions_remaining: int,
    moves_remaining: int,
) -> str:
    """Build a board display for the Captain prompt."""
    rows = []
    rows.append("    1   2   3   4   5   6   7   8")
    rows.append("  +" + "-" * 31 + "+")

    for r in range(8):
        row_letter = chr(ord('A') + r)
        cells = []
        for c in range(8):
            v = revealed_board[r, c]
            if v == HIDDEN:
                cells.append(" ? ")
            elif v == WATER:
                cells.append(" . ")
            elif v > WATER:
                # Ship revealed - show first letter
                names = {1: "R", 2: "G", 3: "P", 4: "O"}
                cells.append(f" {names.get(v, 'S')} ")
        rows.append(f"{row_letter} |" + "|".join(cells) + "|")
        rows.append("  +" + "-" * 31 + "+")

    # Build history string
    history_str = ""
    if history:
        history_entries = []
        for i, (q, a) in enumerate(history):
            ans_str = "Yes" if a == 1 else "No"
            history_entries.append(f"Q{i+1}: {q}\nA{i+1}: {ans_str}")
        history_str = "\n\nGame History:\n" + "\n\n".join(history_entries)

    board_display = "\n".join(rows)
    return f"""
Board Display:
```txt
{board_display}
```
- '?' = unknown tile, '.' = water, 'R' = red ship, 'G' = green ship, 'P' = purple ship, 'O' = orange ship
{history_str}

You have {questions_remaining} questions remaining and {moves_remaining} moves remaining.
"""


def build_decision_prompt(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    questions_remaining: int,
    moves_remaining: int,
    sunk_ships: List[str] = None,
) -> str:
    """Build a prompt for the decision task (ask question or make move)."""
    board_display = build_captain_board_prompt(
        revealed_board, history, questions_remaining, moves_remaining
    )

    sunk_str = ""
    if sunk_ships:
        sunk_str = "Sunk ships: " + ", ".join(sunk_ships)

    return f"""{GAME_SETUP_PROMPT}
{board_display}
{sunk_str}

You are playing as the Captain. Your objective is to find all the ships on the board as efficiently as possible.
Your task is to choose whether you'd like to ask a question about the board to gain more information, or make a move by guessing a tile that you think contains a ship.
Please answer in a single word: 'Question' or 'Move', and enclose your final answer in <answer></answer> tags, e.g. <answer>Question</answer> or <answer>Move</answer>."""


def build_move_prompt(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    questions_remaining: int,
    moves_remaining: int,
    sunk_ships: List[str] = None,
) -> str:
    """Build a prompt for the move task."""
    board_display = build_captain_board_prompt(
        revealed_board, history, questions_remaining, moves_remaining
    )

    sunk_str = ""
    if sunk_ships:
        sunk_str = "Sunk ships: " + ", ".join(sunk_ships)

    return f"""{GAME_SETUP_PROMPT}
{board_display}
{sunk_str}

You are playing as the Captain. Your objective is to find all the ships on the board as efficiently as possible.
Your task is to give the coordinates of the hidden tile you think is most likely to contain a ship. Hidden tiles are marked by '?'. Respond with only the coordinates (e.g., A1, B2, etc.), and enclose your answer in <answer></answer> tags, e.g. <answer>A1</answer>."""


def build_question_prompt(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    questions_remaining: int,
    moves_remaining: int,
    sunk_ships: List[str] = None,
) -> str:
    """Build a prompt for the question task."""
    board_display = build_captain_board_prompt(
        revealed_board, history, questions_remaining, moves_remaining
    )

    sunk_str = ""
    if sunk_ships:
        sunk_str = "Sunk ships: " + ", ".join(sunk_ships)

    return f"""{GAME_SETUP_PROMPT}
{board_display}
{sunk_str}

You are playing as the Captain. Your objective is to find all the ships on the board as efficiently as possible.
Your task is to ask a single question that will help you gain the most information possible about the position of the remaining hidden ships on the board.
You can ask any question, but it must be answerable with a Boolean answer (Yes/No).
Make sure to enclose your question in <answer></answer> tags, e.g. <answer>Is the sky blue?</answer>."""


def build_eig_question_prompt(
    revealed_board: np.ndarray,
    history: List[Tuple[str, int]],
    questions_remaining: int,
    moves_remaining: int,
    sunk_ships: List[str] = None,
    n_questions: int = 5,
) -> str:
    """Build a prompt for generating multiple candidate questions for EIG ranking."""
    board_display = build_captain_board_prompt(
        revealed_board, history, questions_remaining, moves_remaining
    )

    sunk_str = ""
    if sunk_ships:
        sunk_str = "Sunk ships: " + ", ".join(sunk_ships)

    return f"""{GAME_SETUP_PROMPT}
{board_display}
{sunk_str}

You are playing as the Captain. Your objective is to find all the ships on the board as efficiently as possible.
Your task is to generate {n_questions} different questions that will help you gain the most information possible about the position of the remaining hidden ships on the board.
Each question must be answerable with a Boolean answer (Yes/No).
Generate {n_questions} DISTINCT questions - do not repeat questions you may have already asked.
Make sure each question is informative and could potentially eliminate many possible ship configurations.
Return your questions as a JSON dictionary wrapped in <answer></answer> tags:
<answer>{{"1": "Is there a ship in row A?", "2": "Is the orange ship horizontal?", ...}}</answer>"""


def parse_coordinate(coord: str) -> Optional[Tuple[int, int]]:
    """Parse a coordinate like 'A1' into (row, col)."""
    coord = coord.strip().upper()
    match = re.match(r"([A-H])(\d)", coord)
    if match:
        row = ord(match.group(1)) - ord('A')
        col = int(match.group(2)) - 1
        if 0 <= row < 8 and 0 <= col < 8:
            return row, col
    return None


def parse_sunk_ships(revealed_board: np.ndarray) -> List[str]:
    """Determine which ships have been sunk from the revealed board."""
    ship_colors = {1: "red", 2: "green", 3: "purple", 4: "orange"}
    ship_lengths = {1: 2, 2: 3, 3: 4, 4: 5}
    sunk = []

    for code, color in ship_colors.items():
        # Find all tiles for this ship
        ship_tiles = np.where(revealed_board == code)
        if len(ship_tiles[0]) == ship_lengths[code]:
            # All tiles revealed = sunk
            sunk.append(color)
    return sunk


class CaptainAgent:
    """Base Captain agent class."""

    def __init__(self, model: Any = None):
        self.model = model

    def decide(
        self,
        revealed_board: np.ndarray,
        history: List[Tuple[str, int]],
        questions_remaining: int,
        moves_remaining: int,
    ) -> str:
        """Decision: return 'Question' or 'Move'."""
        raise NotImplementedError

    def choose_move(
        self,
        revealed_board: np.ndarray,
        history: List[Tuple[str, int]],
        questions_remaining: int,
        moves_remaining: int,
    ) -> Tuple[int, int]:
        """Choose a tile to shoot at. Returns (row, col)."""
        raise NotImplementedError

    def ask_question(
        self,
        revealed_board: np.ndarray,
        history: List[Tuple[str, int]],
        questions_remaining: int,
        moves_remaining: int,
    ) -> str:
        """Ask a question. Returns the question text."""
        raise NotImplementedError


class RandomCaptain(CaptainAgent):
    """Random baseline: picks random hidden tiles to shoot at."""

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        hidden = np.where(revealed_board == HIDDEN)
        if len(hidden[0]) == 0:
            return 0, 0
        idx = random.randint(0, len(hidden[0]) - 1)
        return hidden[0][idx], hidden[1][idx]

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Is there a ship in row A?"


class GreedyCaptain(CaptainAgent):
    """
    Greedy baseline: always shoots at the tile with highest posterior hit probability.

    Uses a large pre-generated board pool cached at module level for all instances,
    filtered for consistency with the revealed board using soft weighting.
    """

    # Module-level cache: pool per size
    _pool_cache: dict = {}
    _template_answer_cache: dict = {}

    def __init__(self, model=None, n_particles=200, board_pool_size=50000):
        super().__init__(model)
        self.n_particles = n_particles
        self.board_pool_size = board_pool_size

    def _ensure_pool(self):
        """Get or generate the cached board pool and pre-compute template answers."""
        size = self.board_pool_size
        if size not in GreedyCaptain._pool_cache:
            from method.battleship import BoardGenerator, BOARD_SIZE, WATER
            import time
            t0 = time.time()
            pool = []
            for i in range(size):
                try:
                    board = BoardGenerator.generate(seed=42 + i * 31337)
                    pool.append(board.get_full_board())
                except Exception:
                    pass
            if pool:
                boards = np.stack(pool)
                GreedyCaptain._pool_cache[size] = boards
            else:
                boards = np.zeros((1, 8, 8), dtype=np.int32)
                GreedyCaptain._pool_cache[size] = boards
            # Pre-compute all template question answers for the pool
            # This is a (n_templates, n_pool) bool array
            template_answers = self._precompute_template_answers(boards)
            GreedyCaptain._template_answer_cache[size] = template_answers
            print(f"Pool init: {boards.shape}, {time.time()-t0:.1f}s")
        return GreedyCaptain._pool_cache[size]

    def _precompute_template_answers(self, pool):
        """Pre-compute all template question answers for all pool boards (vectorized)."""
        n_pool = pool.shape[0]
        half = 8 // 2
        answers = []  # list of (n_pool,) bool arrays

        # Row questions: "Is there a ship in row X?"
        for row in range(8):
            answers.append((pool[:, row, :] != WATER).any(axis=1))

        # Column questions: "Is there a ship in column Y?"
        for col in range(8):
            answers.append((pool[:, :, col] != WATER).any(axis=1))

        # Quadrant questions
        for qr in range(2):
            for qc in range(2):
                q = (pool[:, qr*half:(qr+1)*half, qc*half:(qc+1)*half] != WATER).any(axis=(1, 2))
                answers.append(q)

        return np.array(answers, dtype=bool)  # shape: (n_templates, n_pool)

    def _get_template_answers(self):
        """Get pre-computed template answers for the pool."""
        size = self.board_pool_size
        if size not in GreedyCaptain._template_answer_cache:
            self._ensure_pool()  # ensures both pool and answers are computed
        return GreedyCaptain._template_answer_cache[size]

    def _filter_pool_for_consistency(self, pool, revealed_board, history, template_answers):
        """Fast vectorized pool filtering for revealed cells AND history."""
        n_pool = pool.shape[0]
        n_templates = template_answers.shape[0]
        hidden_mask = (revealed_board == -1)
        water_mask = (revealed_board == 0)
        ship_mask = (revealed_board > 0)

        # Step 1: revealed-cell consistency
        water_ok = (~water_mask) | (pool == 0)
        ship_ok = (~ship_mask) | (pool == revealed_board)
        keep_mask = water_ok.all(axis=(1, 2)) & ship_ok.all(axis=(1, 2))

        # Step 2: history consistency using pre-computed template answers
        if history and keep_mask.sum() > 0:
            # Template index mapping: 0-7=row questions, 8-15=col, 16-19=quadrants
            template_map = {}  # question text -> template index
            # Row questions
            for row in range(8):
                q_text = f"Is there a ship in row {chr(ord('A') + row)}?"
                template_map[q_text] = row
            # Column questions
            for col in range(8):
                q_text = f"Is there a ship in column {col + 1}?"
                template_map[q_text] = 8 + col
            # Quadrant questions
            idx = 16
            for qr in range(2):
                for qc in range(2):
                    q_text = f"Is there a ship in the {'upper' if qr == 0 else 'lower'} {'left' if qc == 0 else 'right'} quadrant?"
                    template_map[q_text] = idx
                    idx += 1

            for q_text, expected_answer in history:
                if q_text in template_map:
                    t_idx = template_map[q_text]
                    # Keep boards where answer matches expected
                    keep_mask &= (template_answers[t_idx] == bool(expected_answer))

        return keep_mask

    def _compute_soft_weights_with_history(self, pool, revealed_board, history, template_answers, epsilon=0.5):
        """Compute soft weights based on revealed cells AND history using pre-computed answers.

        Uses the same epsilon=0.5 as revealed-cell soft weighting for consistency.
        """
        n_pool = pool.shape[0]
        weights = np.ones(n_pool)

        # Revealed-cell soft weights
        water_mask = (revealed_board == 0)
        ship_mask = (revealed_board > 0)

        if water_mask.any():
            water_mismatch = (pool != 0) & water_mask
            water_errors = water_mismatch.sum(axis=(1, 2))
            weights *= (epsilon ** water_errors)

        if ship_mask.any():
            ship_mismatch = (pool != revealed_board) & ship_mask
            ship_errors = ship_mismatch.sum(axis=(1, 2))
            weights *= (epsilon ** ship_errors)

        # History soft weights using pre-computed template answers
        if history:
            # Build template index mapping
            template_map = {}
            for row in range(8):
                q_text = f"Is there a ship in row {chr(ord('A') + row)}?"
                template_map[q_text] = row
            for col in range(8):
                q_text = f"Is there a ship in column {col + 1}?"
                template_map[q_text] = 8 + col
            idx = 16
            for qr in range(2):
                for qc in range(2):
                    q_text = f"Is there a ship in the {'upper' if qr == 0 else 'lower'} {'left' if qc == 0 else 'right'} quadrant?"
                    template_map[q_text] = idx
                    idx += 1

            for q_text, expected_answer in history:
                if q_text in template_map:
                    t_idx = template_map[q_text]
                    board_answers = template_answers[t_idx]
                    # Weight *= epsilon if answer doesn't match
                    mismatch = board_answers != bool(expected_answer)
                    weights *= np.where(mismatch, epsilon, 1.0)

        return weights

    def _filter_boards(self, pool, revealed_board):
        """Filter pool to boards consistent with revealed board (vectorized)."""
        if pool.size == 0:
            return pool
        revealed = revealed_board
        # Hidden cells: anything is consistent
        hidden_mask = (revealed == -1)
        # Water cells: board must have WATER (0)
        water_mask = (revealed == 0)
        # Ship cells: board must have same ship code
        ship_mask = (revealed > 0)

        # For water: any non-zero is inconsistent
        water_ok = (~water_mask) | (pool == 0)
        # For ships: must match exactly
        ship_ok = (~ship_mask) | (pool == revealed)
        # All conditions must hold simultaneously across all cells
        consistent = water_ok.all(axis=(1, 2)) & ship_ok.all(axis=(1, 2))

        return pool[consistent]

    def _compute_soft_weights(self, pool, revealed_board, epsilon=0.5):
        """Compute soft weights for boards based on consistency with revealed cells.

        Boards matching all revealed cells get weight 1.
        Boards with mismatches get weight epsilon per mismatch.
        This gives a soft posterior instead of hard filtering.
        """
        n = pool.shape[0]
        if n == 0:
            return np.ones(1)

        hidden_mask = (revealed_board == -1)
        water_mask = (revealed_board == 0)
        ship_mask = (revealed_board > 0)

        # For each board, count mismatches
        weights = np.ones(n)

        if water_mask.any():
            # Water mismatch: board has ship where revealed water
            water_mismatch = (pool != 0) & water_mask  # True where board has ship and revealed has water
            water_errors = water_mismatch.sum(axis=(1, 2))  # number of water mismatches
            weights *= (epsilon ** water_errors)

        if ship_mask.any():
            # Ship mismatch: board doesn't have the same ship code
            ship_mismatch = (pool != revealed_board) & ship_mask  # True where revealed has ship but board doesn't match
            ship_errors = ship_mismatch.sum(axis=(1, 2))  # number of ship mismatches
            weights *= (epsilon ** ship_errors)

        return weights

    def get_consistent_pool(self, revealed_board):
        """Get the filtered pool of boards consistent with revealed board."""
        pool = self._ensure_pool()
        consistent = self._filter_boards(pool, revealed_board)
        if consistent.shape[0] < 20:
            consistent = pool
        return consistent

    def compute_eig_from_pool(self, consistent_pool, question_fn, epsilon=0.5):
        """Compute EIG for a question using the consistent board pool."""
        if consistent_pool.shape[0] == 0:
            return 0.0
        # Compute p_t: fraction of boards where question = "yes"
        yes_count = 0
        for fb in consistent_pool:
            if question_fn(fb) == 1:
                yes_count += 1
        p_t = yes_count / consistent_pool.shape[0]
        # EIG formula: H_b(ε + (1-2ε) * p_t) - H_b(ε)
        noisy_p = epsilon + (1 - 2 * epsilon) * p_t
        noisy_p = max(0.0, min(1.0, noisy_p))
        # Binary entropy
        def h_b(p):
            if p <= 0 or p >= 1:
                return 0.0
            return -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        return h_b(noisy_p) - h_b(epsilon)

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        pool = self._ensure_pool()
        consistent = self._filter_boards(pool, revealed_board)

        if consistent.shape[0] < 20:
            # Use soft weighting instead of hard filtering
            weights = self._compute_soft_weights(pool, revealed_board)
            # Compute weighted hit probabilities
            hidden_mask = (revealed_board == -1)
            ship_mask = (pool != 0)  # (n, 8, 8)
            weighted_hits = ship_mask * weights[:, None, None]
            total_weight = weights.sum()
            probs = weighted_hits.sum(axis=0) / total_weight if total_weight > 0 else np.zeros((8, 8))
        else:
            # Use hard-filtered consistent boards
            n = consistent.shape[0]
            hidden_mask = (revealed_board == -1)
            hit_counts = np.sum(consistent != 0, axis=0)
            probs = hit_counts / n

        # Mask out already-revealed cells
        probs_masked = np.where(hidden_mask, probs, -1.0)
        best_idx = np.unravel_index(np.argmax(probs_masked), (8, 8))
        return tuple(int(x) for x in best_idx)

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Is there a ship in row A?"


class LMCaptain(CaptainAgent):
    """Pure language model Captain."""

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_decision_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=32)
        answer = extract_answer(response, "default")
        if answer and "question" in answer.lower():
            return "Question"
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_move_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=32)
        coord = extract_answer(response, "coordinate")
        if coord:
            parsed = parse_coordinate(coord)
            if parsed:
                return parsed
        # Fallback to greedy
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=500, seed=42
        )
        return pf.best_move()

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_question_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=256)
        return extract_answer(response, "question") or "Is there a ship in row A?"


class BayesQCaptain(CaptainAgent):
    """Bayesian question selection: select questions that maximize EIG."""

    def __init__(self, model: Any = None, n_particles: int = 500, n_candidates: int = 10):
        super().__init__(model)
        self.n_particles = n_particles
        self.n_candidates = n_candidates

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        if self.model is None:
            return "Move"
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_decision_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=32)
        answer = extract_answer(response, "default")
        if answer and "question" in answer.lower():
            return "Question"
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        if self.model is not None:
            sunk = parse_sunk_ships(revealed_board)
            prompt = build_move_prompt(
                revealed_board, history, questions_remaining, moves_remaining, sunk
            )
            response = self.model.generate(prompt, max_tokens=32)
            coord = extract_answer(response, "coordinate")
            if coord:
                parsed = parse_coordinate(coord)
                if parsed:
                    return parsed
        # Fallback: use greedy (Bayes-M)
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )
        return pf.best_move()

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        """Ask the question with highest EIG."""
        sunk = parse_sunk_ships(revealed_board)

        # Get LM-generated candidate questions
        prompt = build_eig_question_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk,
            n_questions=self.n_candidates
        )
        response = self.model.generate(prompt, max_tokens=512)

        # Parse JSON questions
        import json
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                # Try to find a JSON object
                text = json_match.group()
                # Find the outer braces
                start = text.find('{')
                end = text.rfind('}') + 1
                if start >= 0 and end > start:
                    json_str = text[start:end]
                    questions_dict = json.loads(json_str)
                    candidate_texts = list(questions_dict.values())
                else:
                    candidate_texts = []
            else:
                candidate_texts = []
        except (json.JSONDecodeError, Exception):
            candidate_texts = []

        # Build particle filter
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )

        # Convert questions to functions and evaluate EIG
        all_questions = question_templates_to_functions(candidate_texts)
        if not all_questions:
            # Fallback to templates only
            all_questions = question_templates_to_functions([])

        best_eig = -1.0
        best_q = "Is there a ship in row A?"
        best_fn = lambda b: int(np.any(b[0, :] != WATER))

        for q_text, q_fn in all_questions:
            try:
                eig = pf.compute_eig(q_fn)
                if eig > best_eig:
                    best_eig = eig
                    best_q = q_text
                    best_fn = q_fn
            except Exception:
                continue

        return best_q


class BayesMCaptain(GreedyCaptain):
    """Bayesian move selection: uses posterior hit probabilities for moves."""

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        if self.model is None:
            # Interleave questions and moves: ask with probability qr/(qr+mr).
            # This naturally spaces out 15 questions across ~30 turns.
            if questions_remaining > 0:
                p_ask = questions_remaining / (questions_remaining + moves_remaining)
                if np.random.random() < p_ask:
                    return "Question"
            return "Move"
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_decision_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=32)
        answer = extract_answer(response, "default")
        if answer and "question" in answer.lower():
            return "Question"
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining, top_k: int = 100):
        """Fast move selection using soft-weighted pool based on history.

        Args:
            top_k: If > 0, keep only top-k boards by soft weight for move selection.
                   This concentrates the hit probability on the most likely boards.
        """
        pool = self._ensure_pool()
        n_pool = pool.shape[0]
        if n_pool == 0:
            return (0, 0)

        hidden_mask = (revealed_board == -1)
        template_answers = self._get_template_answers()

        # Compute soft weights based on revealed cells and history
        weights = self._compute_soft_weights_with_history(
            pool, revealed_board, history, template_answers
        )

        # Optionally filter to top-k boards for sharper probability estimates
        if top_k > 0 and weights.sum() > 0:
            topk_idx = np.argsort(weights)[-top_k:]
            topk_pool = pool[topk_idx]
            topk_weights = weights[topk_idx]
            ship_mask = (topk_pool != 0)
            weighted_hits = ship_mask * topk_weights[:, None, None]
            total_weight = topk_weights.sum()
            probs = weighted_hits.sum(axis=0) / total_weight if total_weight > 0 else np.zeros((8, 8))
        else:
            # Weighted hit probability: each board's weight × whether it has a ship
            ship_mask = (pool != 0)  # (n_pool, 8, 8)
            weighted_hits = ship_mask * weights[:, None, None]
            total_weight = weights.sum()
            probs = weighted_hits.sum(axis=0) / total_weight if total_weight > 0 else np.zeros((8, 8))

        probs_masked = np.where(hidden_mask, probs, -1.0)
        best_idx = np.unravel_index(np.argmax(probs_masked), (8, 8))
        return tuple(int(x) for x in best_idx)

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        """EIG-based question selection (Bayes-Q) for Bayes-M ablation."""
        if self.model is not None:
            sunk = parse_sunk_ships(revealed_board)
            prompt = build_question_prompt(
                revealed_board, history, questions_remaining, moves_remaining, sunk
            )
            response = self.model.generate(prompt, max_tokens=256)
            return extract_answer(response, "question") or "Is there a ship in row A?"

        pool = self._ensure_pool()
        n_pool = pool.shape[0]
        if n_pool == 0:
            return "Is there a ship in row A?"

        template_answers = self._get_template_answers()

        # Template texts in same order as pre-computed answers
        template_texts = []
        for row in range(8):
            template_texts.append(f"Is there a ship in row {chr(ord('A') + row)}?")
        for col in range(8):
            template_texts.append(f"Is there a ship in column {col + 1}?")
        for qr in range(2):
            for qc in range(2):
                template_texts.append(
                    f"Is there a ship in the {'upper' if qr == 0 else 'lower'} {'left' if qc == 0 else 'right'} quadrant?"
                )

        eps = 0.1

        def h_b(p):
            if p <= 0 or p >= 1:
                return 0.0
            return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

        best_eig = -1.0
        best_q = "Is there a ship in row A?"

        for t_idx, q_text in enumerate(template_texts):
            yes_count = template_answers[t_idx].sum()
            p_t = yes_count / n_pool
            noisy_p = eps + (1 - 2 * eps) * p_t
            noisy_p = max(0.0, min(1.0, noisy_p))
            eig = h_b(noisy_p) - h_b(eps)
            if eig > best_eig:
                best_eig = eig
                best_q = q_text

        return best_q


class BayesQMCaptain(GreedyCaptain):
    """Combined Bayes-Q and Bayes-M strategy."""

    def __init__(self, model: Any = None, n_particles: int = 500, n_candidates: int = 10):
        # Initialize GreedyCaptain's pool infrastructure
        GreedyCaptain.__init__(self, model=model, n_particles=n_particles, board_pool_size=50000)
        self.n_candidates = n_candidates

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        if self.model is None:
            # Interleave questions and moves: ask with probability qr/(qr+mr).
            # This naturally spaces out 15 questions across ~30 turns.
            if questions_remaining > 0:
                p_ask = questions_remaining / (questions_remaining + moves_remaining)
                if np.random.random() < p_ask:
                    return "Question"
            return "Move"
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_decision_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=32)
        answer = extract_answer(response, "default")
        if answer and "question" in answer.lower():
            return "Question"
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining, top_k: int = 100):
        """Fast move selection using soft-weighted pool with top-k filtering."""
        pool = self._ensure_pool()
        n_pool = pool.shape[0]
        if n_pool == 0:
            return (0, 0)

        hidden_mask = (revealed_board == -1)
        template_answers = self._get_template_answers()

        # Soft weights based on revealed cells AND history
        weights = self._compute_soft_weights_with_history(
            pool, revealed_board, history, template_answers
        )

        # Top-k filtering: keep only the most consistent boards for sharper hit probs
        if top_k > 0 and weights.sum() > 0:
            topk_idx = np.argsort(weights)[-top_k:]
            topk_pool = pool[topk_idx]
            topk_weights = weights[topk_idx]
            ship_mask = (topk_pool != 0)
            weighted_hits = ship_mask * topk_weights[:, None, None]
            total_weight = topk_weights.sum()
            probs = weighted_hits.sum(axis=0) / total_weight if total_weight > 0 else np.zeros((8, 8))
        else:
            ship_mask = (pool != 0)
            weighted_hits = ship_mask * weights[:, None, None]
            total_weight = weights.sum()
            probs = weighted_hits.sum(axis=0) / total_weight if total_weight > 0 else np.zeros((8, 8))

        probs_masked = np.where(hidden_mask, probs, -1.0)
        best_idx = np.unravel_index(np.argmax(probs_masked), (8, 8))
        return tuple(int(x) for x in best_idx)

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        """Use Bayes-Q to select the best question via EIG maximization using pre-computed answers."""
        pool = self._ensure_pool()
        n_pool = pool.shape[0]
        if n_pool == 0:
            return "Is there a ship in row A?"

        template_answers = self._get_template_answers()

        # Template texts in same order as pre-computed answers
        template_texts = []
        # Row questions (0-7)
        for row in range(8):
            template_texts.append(f"Is there a ship in row {chr(ord('A') + row)}?")
        # Column questions (8-15)
        for col in range(8):
            template_texts.append(f"Is there a ship in column {col + 1}?")
        # Quadrant questions (16-19)
        for qr in range(2):
            for qc in range(2):
                template_texts.append(
                    f"Is there a ship in the {'upper' if qr == 0 else 'lower'} {'left' if qc == 0 else 'right'} quadrant?"
                )

        eps = 0.1

        def h_b(p):
            if p <= 0 or p >= 1:
                return 0.0
            return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

        best_eig = -1.0
        best_q = "Is there a ship in row A?"

        # Evaluate EIG for each template using pre-computed answers (vectorized)
        for t_idx, q_text in enumerate(template_texts):
            yes_count = template_answers[t_idx].sum()  # fast numpy sum
            p_t = yes_count / n_pool
            noisy_p = eps + (1 - 2 * eps) * p_t
            noisy_p = max(0.0, min(1.0, noisy_p))
            eig = h_b(noisy_p) - h_b(eps)
            if eig > best_eig:
                best_eig = eig
                best_q = q_text

        return best_q


class BayesQMDCaptain(BayesQMCaptain):
    """Full Bayes-QMD: adds one-step lookahead decision making."""

    def __init__(self, model: Any = None, n_particles: int = 500, n_candidates: int = 10,
                 gamma: float = 0.95):
        super().__init__(model, n_particles, n_candidates)
        self.gamma = gamma

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        """
        One-step lookahead decision: compare expected post-question hit prob
        with current best hit prob.
        """
        if self.model is None:
            # Interleave questions and moves: ask with probability qr/(qr+mr).
            if questions_remaining > 0:
                p_ask = questions_remaining / (questions_remaining + moves_remaining)
                if np.random.random() < p_ask:
                    return "Question"
            return "Move"
        if questions_remaining <= 0:
            return "Move"

        sunk = parse_sunk_ships(revealed_board)

        # Get consistent board pool
        consistent = self.get_consistent_pool(revealed_board)
        if consistent.shape[0] == 0:
            return "Move"

        # Get best question (Bayes-Q)
        best_q = self.ask_question(revealed_board, history, questions_remaining, moves_remaining)
        q_fn = self._question_to_fn(best_q, revealed_board)

        # Compute pre-question best move and hit probability from pool
        hidden_mask = (revealed_board == -1)
        n = consistent.shape[0]
        hit_counts = np.sum(consistent != 0, axis=0)
        probs = hit_counts / n
        probs_masked = np.where(hidden_mask, probs, -1.0)
        pre_row, pre_col = np.unravel_index(np.argmax(probs_masked), (8, 8))
        pre_hit_prob = probs[pre_row, pre_col]

        # Compute p_t for the question (fraction of boards where q_fn = 1)
        yes_count = sum(1 for fb in consistent if q_fn(fb) == 1)
        p_t = yes_count / n

        # Compute EIG for the question
        eig = self.compute_eig_from_pool(consistent, q_fn)

        # Expected post-question hit probability
        post_hit_prob = pre_hit_prob + self.gamma * eig * (1 - pre_hit_prob)

        # Decision: ask if expected improvement outweighs immediate action
        if post_hit_prob > pre_hit_prob:
            return "Question"
        return "Move"

    def _question_to_fn(self, question: str, revealed_board: np.ndarray) -> Callable:
        """Convert a question string to a function."""
        all_questions = question_templates_to_functions([question])
        for _, q_fn in all_questions:
            return q_fn
        return lambda b: 1
