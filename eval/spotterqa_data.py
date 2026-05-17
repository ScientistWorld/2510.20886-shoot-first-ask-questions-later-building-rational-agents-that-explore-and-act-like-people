#!/usr/bin/env python3
"""Method-agnostic SpotterQA example generation."""
from __future__ import annotations

from typing import Any

import numpy as np

from eval.battleship import BoardGenerator, HIDDEN
from eval.questions import QUESTION_BANK


def generate_spotterqa_examples(n_boards: int = 18) -> list[dict[str, Any]]:
    """Generate fixed board-question examples with partial board state."""
    examples: list[dict[str, Any]] = []

    for board_seed in range(1, n_boards + 1):
        board = BoardGenerator.generate(seed=board_seed * 1000 + 42)
        full_board = board.get_full_board()

        candidates = list(range(len(QUESTION_BANK)))
        rng = np.random.RandomState(board_seed * 12345)
        selected = rng.choice(candidates, 5, replace=False)

        for q_idx in selected:
            q_template = QUESTION_BANK[q_idx]
            reveal_mask = rng.choice(64, size=8 + board_seed % 16, replace=False)
            partial_board = np.full_like(full_board, HIDDEN)
            for idx in reveal_mask:
                r, c = int(idx) // 8, int(idx) % 8
                partial_board[r, c] = full_board[r, c]

            try:
                true_answer = int(q_template.fn(full_board, partial_board))
            except Exception:
                continue

            examples.append({
                "board_id": f"B{board_seed:02d}",
                "question": q_template.text,
                "true_answer": true_answer,
                "full_board": full_board.tolist(),
                "partial_board": partial_board.tolist(),
            })

    return examples
