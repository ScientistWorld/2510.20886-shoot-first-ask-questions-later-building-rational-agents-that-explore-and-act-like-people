from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from eval.battleship import BOARD_SIZE, HIDDEN, SHIP_CODES, WATER


QuestionFn = Callable[[np.ndarray, np.ndarray], int]


@dataclass(frozen=True)
class QuestionTemplate:
    text: str
    fn: QuestionFn


def _remaining_ship_mask(full_board: np.ndarray, partial_board: np.ndarray) -> np.ndarray:
    return (full_board != WATER) & (partial_board == HIDDEN)


def _region_mask(kind: str) -> np.ndarray:
    mask = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    half = BOARD_SIZE // 2
    if kind == "upper half":
        mask[:half, :] = True
    elif kind == "lower half":
        mask[half:, :] = True
    elif kind == "left half":
        mask[:, :half] = True
    elif kind == "right half":
        mask[:, half:] = True
    elif kind == "upper left quadrant":
        mask[:half, :half] = True
    elif kind == "upper right quadrant":
        mask[:half, half:] = True
    elif kind == "lower left quadrant":
        mask[half:, :half] = True
    elif kind == "lower right quadrant":
        mask[half:, half:] = True
    else:
        raise ValueError(f"Unknown region: {kind}")
    return mask


def _is_horizontal(full_board: np.ndarray, ship_code: int) -> int:
    rows, _ = np.where(full_board == ship_code)
    if len(rows) == 0:
        return 0
    return int(len(np.unique(rows)) == 1)


def build_question_bank() -> List[QuestionTemplate]:
    templates: List[QuestionTemplate] = []

    for row in range(BOARD_SIZE):
        row_letter = chr(ord("A") + row)
        templates.append(
            QuestionTemplate(
                text=f"Is there an unrevealed ship tile in row {row_letter}?",
                fn=lambda full, partial, r=row: int(
                    np.any(_remaining_ship_mask(full, partial)[r, :])
                ),
            )
        )

    for col in range(BOARD_SIZE):
        templates.append(
            QuestionTemplate(
                text=f"Is there an unrevealed ship tile in column {col + 1}?",
                fn=lambda full, partial, c=col: int(
                    np.any(_remaining_ship_mask(full, partial)[:, c])
                ),
            )
        )

    for region in (
        "upper half",
        "lower half",
        "left half",
        "right half",
        "upper left quadrant",
        "upper right quadrant",
        "lower left quadrant",
        "lower right quadrant",
    ):
        mask = _region_mask(region)
        templates.append(
            QuestionTemplate(
                text=f"Is there an unrevealed ship tile in the {region}?",
                fn=lambda full, partial, m=mask: int(
                    np.any(_remaining_ship_mask(full, partial) & m)
                ),
            )
        )

    for ship_code, ship_name in SHIP_CODES.items():
        templates.append(
            QuestionTemplate(
                text=f"Is the {ship_name} ship horizontal?",
                fn=lambda full, partial, code=ship_code: _is_horizontal(full, code),
            )
        )
        templates.append(
            QuestionTemplate(
                text=f"Does the {ship_name} ship have any unrevealed tiles left?",
                fn=lambda full, partial, code=ship_code: int(
                    np.any((full == code) & (partial == HIDDEN))
                ),
            )
        )
        for region in (
            "upper half",
            "lower half",
            "left half",
            "right half",
            "upper left quadrant",
            "upper right quadrant",
            "lower left quadrant",
            "lower right quadrant",
        ):
            mask = _region_mask(region)
            templates.append(
                QuestionTemplate(
                    text=f"Is any part of the {ship_name} ship in the {region}?",
                    fn=lambda full, partial, code=ship_code, m=mask: int(
                        np.any((full == code) & m)
                    ),
                )
            )

    return templates


QUESTION_BANK = build_question_bank()
QUESTION_FN_BY_TEXT: Dict[str, QuestionFn] = {q.text: q.fn for q in QUESTION_BANK}


def lookup_question_fn(question_text: str) -> QuestionFn | None:
    return QUESTION_FN_BY_TEXT.get(question_text)
