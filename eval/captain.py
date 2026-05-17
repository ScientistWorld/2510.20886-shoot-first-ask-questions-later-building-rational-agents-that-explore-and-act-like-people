"""
Base Captain Agent class for Collaborative Battleship.

This module provides the abstract base class and utilities for Captain agents.
Concrete paper-method implementations live in method/captains.py; evaluators
score artifacts and can use this base interface without importing method code.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Tuple, List


def parse_sunk_ships(revealed_board: np.ndarray) -> List[str]:
    """Parse which ships have been sunk from the revealed board."""
    # Ship colors: code -> color
    ship_colors = {1: "Red", 2: "Green", 3: "Purple", 4: "Orange"}
    ship_lengths = {1: 2, 2: 3, 3: 4, 4: 5}
    sunk = []

    for code, color in ship_colors.items():
        # Find all tiles of this ship
        ship_tiles = np.where(revealed_board == code)
        if len(ship_tiles[0]) == 0:
            continue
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
