"""Method-agnostic Spotter interface and answer oracle."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from eval.battleship import HIDDEN, WATER
from eval.questions import lookup_question_fn


class SpotterAgent:
    """Base interface for agents that answer yes/no board questions."""

    def __init__(self, model: Any = None):
        self.model = model

    def answer(
        self,
        full_board: np.ndarray,
        partial_board: np.ndarray,
        question: str,
    ) -> int:
        raise NotImplementedError


def oracle_spotter(full_board: np.ndarray, partial_board: np.ndarray, question: str) -> int:
    """Return the ground-truth yes/no answer for a supported board question."""
    q_fn = lookup_question_fn(question)
    if q_fn is not None:
        return int(q_fn(full_board, partial_board))

    question_lower = question.lower()

    row_match = re.search(r"row\s+([a-h])", question_lower)
    if row_match:
        row = ord(row_match.group(1)) - ord("a")
        return int(np.any(full_board[row, :] != WATER))

    col_match = re.search(r"column\s+(\d)", question_lower)
    if col_match:
        col = int(col_match.group(1)) - 1
        return int(np.any(full_board[:, col] != WATER))

    coord_match = re.search(r"([a-h])(\d)", question_lower)
    if coord_match:
        row = ord(coord_match.group(1)) - ord("a")
        col = int(coord_match.group(2)) - 1
        if 0 <= row < 8 and 0 <= col < 8:
            return int(full_board[row, col] != WATER)

    unrevealed_ships = (partial_board == HIDDEN) & (full_board != WATER)
    return int(np.any(unrevealed_ships))
