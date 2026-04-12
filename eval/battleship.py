"""
Collaborative Battleship: Game Engine

This module implements the core game mechanics for the Collaborative Battleship
game described in the paper. It handles board generation, ship placement,
game state management, and serialization.
"""

from __future__ import annotations

import numpy as np
import random
from typing import List, Tuple, Optional, Dict, Any


# Board symbols
HIDDEN = -1  # Hidden tile (not yet revealed)
WATER = 0   # Water (confirmed empty)
# Ship codes - must match the order of SHIP_LENGTHS (1-indexed for ship ID)
SHIP_CODES = {1: "red", 2: "green", 3: "purple", 4: "orange", 5: "blue"}
SHIP_NAMES = {"red": 1, "green": 2, "purple": 3, "orange": 4, "blue": 5}

# Ship lengths match the paper: R=5, G=4, P=3, O=3, B=2 (5 ships, 17 total tiles)
SHIP_LENGTHS = [5, 4, 3, 3, 2]
BOARD_SIZE = 8


class Ship:
    """Represents a single ship on the board."""

    def __init__(self, length: int, color: str, cells: List[Tuple[int, int]]):
        self.length = length
        self.color = color
        self.cells = cells  # List of (row, col) tuples
        self.code = SHIP_NAMES[color]
        self._sunk = False

    def is_sunk(self, revealed_board: np.ndarray) -> bool:
        """Check if this ship is sunk (all cells revealed)."""
        for r, c in self.cells:
            if revealed_board[r, c] == HIDDEN:
                return False
        return True

    def __repr__(self):
        return f"Ship({self.color}, len={self.length}, sunk={self._sunk})"


class Board:
    """Represents a Battleship board with ship placements."""

    def __init__(self, ships: List[Ship], size: int = BOARD_SIZE):
        self.size = size
        self.ships = ships
        self._full_board = self._build_full_board()
        self._ship_map = {ship.code: ship for ship in ships}

    def _build_full_board(self) -> np.ndarray:
        """Build the full board numpy array."""
        board = np.full((self.size, self.size), WATER, dtype=np.int32)
        for ship in self.ships:
            for r, c in ship.cells:
                board[r, c] = ship.code
        return board

    def get_full_board(self) -> np.ndarray:
        """Get the full board with ship codes."""
        return self._full_board.copy()

    def get_hidden_board(self) -> np.ndarray:
        """Get a board with all tiles hidden (initial state)."""
        return np.full((self.size, self.size), HIDDEN, dtype=np.int32)

    def reveal_tile(self, row: int, col: int) -> Tuple[int, bool]:
        """
        Reveal a tile. Returns (value, was_hit).
        value: 0=water, 1-4=ship code. -1 if already revealed.
        """
        if self._full_board[row, col] != WATER:
            return self._full_board[row, col], True
        return WATER, False

    def check_sunk(self, row: int, col: int, revealed_board: np.ndarray) -> Optional[Ship]:
        """Check if revealing this tile sunk a ship."""
        code = self._full_board[row, col]
        if code == WATER:
            return None
        ship = self._ship_map[code]
        if ship.is_sunk(revealed_board):
            return ship
        return None

    def get_ship_at(self, row: int, col: int) -> Optional[Ship]:
        """Get the ship at a given position, or None if water."""
        code = self._full_board[row, col]
        if code == WATER:
            return None
        return self._ship_map.get(code)


class BoardGenerator:
    """Generates valid Battleship boards."""

    @staticmethod
    def generate(
        size: int = BOARD_SIZE,
        ship_lengths: List[int] = SHIP_LENGTHS,
        seed: Optional[int] = None,
    ) -> Board:
        """
        Generate a random valid Battleship board.
        Ships are placed without overlap or adjacency.
        """
        if seed is not None:
            random_state = random.getstate()
            random.seed(seed)
        else:
            random_state = None

        ships: List[Ship] = []
        colors = ["red", "green", "purple", "orange", "blue"]
        attempts = 0
        max_attempts = 10000

        for length, color in zip(ship_lengths, colors):
            placed = False
            while not placed and attempts < max_attempts:
                attempts += 1
                # Choose orientation
                orientation = random.choice(["horizontal", "vertical"])
                if orientation == "horizontal":
                    max_row = size
                    max_col = size - length + 1
                else:
                    max_row = size - length + 1
                    max_col = size

                if max_row <= 0 or max_col <= 0:
                    continue

                row = random.randint(0, max_row - 1)
                col = random.randint(0, max_col - 1)

                cells = []
                for i in range(length):
                    r = row if orientation == "horizontal" else row + i
                    c = col if orientation == "vertical" else col + i
                    cells.append((r, c))

                # Check for overlap or adjacency
                valid = True
                for ship in ships:
                    for sc in ship.cells:
                        for cc in cells:
                            dr = abs(sc[0] - cc[0])
                            dc = abs(sc[1] - cc[1])
                            # Adjacent or overlapping
                            if dr <= 1 and dc <= 1:
                                valid = False
                                break
                        if not valid:
                            break
                    if not valid:
                        break

                if valid:
                    ships.append(Ship(length, color, cells))
                    placed = True

            if not placed:
                # Fall back: try all positions
                for r in range(size):
                    for c in range(size):
                        for orientation in ["horizontal", "vertical"]:
                            cells = []
                            valid_pos = True
                            for i in range(length):
                                nr = r if orientation == "horizontal" else r + i
                                nc = c if orientation == "vertical" else c + i
                                if nr >= size or nc >= size:
                                    valid_pos = False
                                    break
                                cells.append((nr, nc))

                            if not valid_pos:
                                continue

                            # Check overlap/adjacency
                            valid = True
                            for ship in ships:
                                for sc in ship.cells:
                                    for cc in cells:
                                        dr = abs(sc[0] - cc[0])
                                        dc = abs(sc[1] - cc[1])
                                        if dr <= 1 and dc <= 1:
                                            valid = False
                                            break
                                    if not valid:
                                        break
                                if not valid:
                                    break

                            if valid:
                                ships.append(Ship(length, color, cells))
                                placed = True
                                break
                        if placed:
                            break
                    if placed:
                        break

        if seed is not None and random_state is not None:
            random.setstate(random_state)

        if len(ships) != len(ship_lengths):
            raise ValueError(f"Could not place all ships: {len(ships)}/{len(ship_lengths)}")

        return Board(ships, size)

    @staticmethod
    def generate_predefined(board_id: str, seed: Optional[int] = None) -> Board:
        """Generate a board from a predefined seed for reproducibility."""
        # Use board_id string to derive a seed
        hash_val = hash(board_id)
        gen_seed = (hash_val % 1000000) if seed is None else seed
        return BoardGenerator.generate(seed=gen_seed)


def board_to_string(board: np.ndarray) -> str:
    """Convert a board numpy array to a readable string."""
    rows = []
    for r in range(board.shape[0]):
        row = []
        for c in range(board.shape[1]):
            v = board[r, c]
            if v == HIDDEN:
                row.append("?")
            elif v == WATER:
                row.append(".")
            elif v == 1:
                row.append("R")
            elif v == 2:
                row.append("G")
            elif v == 3:
                row.append("P")
            elif v == 4:
                row.append("O")
            else:
                row.append(str(v))
        rows.append("".join(row))
    return "\n".join(rows)


def board_to_numpy_repr(board: np.ndarray) -> str:
    """Convert a board to numpy array string representation."""
    rows = []
    for r in range(board.shape[0]):
        row_vals = [str(board[r, c]) for c in range(board.shape[1])]
        rows.append("[" + ", ".join(row_vals) + "]")
    return "[" + ", ".join(rows) + "]"


def hidden_board_view(full_board: np.ndarray, revealed_board: np.ndarray) -> np.ndarray:
    """
    Create a partial view of the board from the Captain's perspective.
    Returns a board where only revealed tiles show their true values.
    """
    view = np.full_like(full_board, HIDDEN)
    visible_mask = revealed_board != HIDDEN
    view[visible_mask] = full_board[visible_mask]
    return view
