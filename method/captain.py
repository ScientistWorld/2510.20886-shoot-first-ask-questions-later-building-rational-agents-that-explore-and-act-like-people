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
    """Greedy baseline: always shoots at the tile with highest posterior hit probability."""

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Move"

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        # Build a particle filter
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=500, seed=42
        )
        return pf.best_move()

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


class BayesMCaptain(CaptainAgent):
    """Bayesian move selection: uses posterior hit probabilities for moves."""

    def __init__(self, model: Any = None, n_particles: int = 500):
        super().__init__(model)
        self.n_particles = n_particles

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
        # Use Bayesian move selection
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )
        return pf.best_move()

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        sunk = parse_sunk_ships(revealed_board)
        prompt = build_question_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk
        )
        response = self.model.generate(prompt, max_tokens=256)
        return extract_answer(response, "question") or "Is there a ship in row A?"


class BayesQMCaptain(CaptainAgent):
    """Combined Bayes-Q and Bayes-M strategy."""

    def __init__(self, model: Any = None, n_particles: int = 500, n_candidates: int = 10):
        super().__init__(model)
        self.n_particles = n_particles
        self.n_candidates = n_candidates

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
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )
        return pf.best_move()

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        """Use Bayes-Q to select the best question."""
        sunk = parse_sunk_ships(revealed_board)

        # Get LM-generated candidate questions
        prompt = build_eig_question_prompt(
            revealed_board, history, questions_remaining, moves_remaining, sunk,
            n_questions=self.n_candidates
        )
        response = self.model.generate(prompt, max_tokens=512)

        # Parse JSON questions
        import json
        candidate_texts = []
        try:
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                text = json_match.group()
                start = text.find('{')
                end = text.rfind('}') + 1
                if start >= 0 and end > start:
                    json_str = text[start:end]
                    questions_dict = json.loads(json_str)
                    candidate_texts = list(questions_dict.values())
        except (json.JSONDecodeError, Exception):
            pass

        # Build particle filter
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )

        # Evaluate EIG for all candidates
        all_questions = question_templates_to_functions(candidate_texts)
        if not all_questions:
            all_questions = question_templates_to_functions([])

        best_eig = -1.0
        best_q = "Is there a ship in row A?"

        for q_text, q_fn in all_questions:
            try:
                eig = pf.compute_eig(q_fn)
                if eig > best_eig:
                    best_eig = eig
                    best_q = q_text
            except Exception:
                continue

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
        if questions_remaining <= 0:
            return "Move"

        sunk = parse_sunk_ships(revealed_board)
        pf = build_particle_filter_from_revealed(
            revealed_board, history, n_particles=self.n_particles, seed=42
        )

        # Get best question (Bayes-Q)
        best_q = self.ask_question(revealed_board, history, questions_remaining, moves_remaining)
        q_fn = self._question_to_fn(best_q, revealed_board)

        # Compute pre-question best move and hit probability
        pre_row, pre_col = pf.best_move()
        pre_hit_prob = pf.compute_hit_probability(pre_row, pre_col)

        # Compute p_t for the question
        p_t = pf.compute_p_t(q_fn)

        # Compute expected post-question hit probability
        # Using the EIG formula: post_hit ≈ pre_hit + gamma * EIG
        eig = pf.compute_eig(q_fn)
        epsilon = pf.epsilon
        # Approximate: information gain helps proportionally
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
