"""Collaborative Battleship engine (public).

Everything the CaptainQA evaluation needs, in one numpy-only module:

* boards in the paper's format (8x8, -1 hidden, 0 water, 1..4 = R, G, P, O ships),
* the paper's board prior and a vectorised conditional sampler that draws boards
  consistent with a partially revealed board and the ship tracker (the same
  generative process as the official ``FastSampler``),
* a small JSON question language (the yes/no questions a Captain may ask) and
  its vectorised interpreter,
* a noisy Spotter (binary symmetric channel), the game loop, the per-game
  metrics, the evaluator's own EIG measurement and the board-matched win rate,
* the JSON-lines protocol used to run a Captain as a subprocess,
* the two evaluator-owned baselines (Random and Greedy/MAP shooter).

Methods may import this module (``from eval import engine``) for the sampler and
the question interpreter.  The hidden test ships its own frozen copy, so editing
this file never changes how the hidden test scores a method.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Rules (paper Sec. 2, 4.3 and App. A)
# --------------------------------------------------------------------------

BOARD_SIZE = 8
N_TILES = BOARD_SIZE * BOARD_SIZE
HIDDEN = -1
WATER = 0
SHIP_LABELS = ("R", "G", "P", "O")
LABEL_TO_CODE = {"R": 1, "G": 2, "P": 3, "O": 4}
CODE_TO_LABEL = {v: k for k, v in LABEL_TO_CODE.items()}
SHIP_CODES = (1, 2, 3, 4)
SHIP_LENGTHS = (2, 3, 4, 5)
MAX_QUESTIONS = 15
MAX_MOVES = 40

# The environment's Spotter answers through a binary symmetric channel with
# this flip probability (the paper models its fixed GPT-5 Spotter as BSC(0.1)).
SPOTTER_EPSILON = 0.1
# The evaluator measures question quality with the paper's EIG_eps, eps = 0.1.
EIG_EPSILON = 0.1
EIG_SAMPLES = 1000
GREEDY_SAMPLES = 1000

ROW_LETTERS = "ABCDEFGH"
TILE_NAMES = [f"{ROW_LETTERS[r]}{c + 1}" for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)]
TILE_INDEX = {name: i for i, name in enumerate(TILE_NAMES)}

RULES = {
    "board_size": BOARD_SIZE,
    "max_questions": MAX_QUESTIONS,
    "max_moves": MAX_MOVES,
    "spotter_epsilon": SPOTTER_EPSILON,
    "ship_labels": {"R": 1, "G": 2, "P": 3, "O": 4},
    "ship_lengths": list(SHIP_LENGTHS),
}


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def eig_from_p(p_yes: float, epsilon: float) -> float:
    """EIG_eps(q) = H_b(eps + (1 - 2 eps) p) - H_b(eps)   (paper Eq. 4)."""
    p_noisy = epsilon + (1.0 - 2.0 * epsilon) * min(1.0, max(0.0, p_yes))
    return max(0.0, binary_entropy(p_noisy) - binary_entropy(epsilon))


MAX_EIG = 1.0 - binary_entropy(EIG_EPSILON)  # 0.531 bits

# --------------------------------------------------------------------------
# Ship spans
# --------------------------------------------------------------------------


def _build_spans():
    masks: List[np.ndarray] = []
    lengths: List[int] = []
    horizontal: List[bool] = []
    for length in SHIP_LENGTHS:
        for r in range(BOARD_SIZE - length + 1):
            for c in range(BOARD_SIZE):
                m = np.zeros(N_TILES, dtype=bool)
                m[[(r + d) * BOARD_SIZE + c for d in range(length)]] = True
                masks.append(m)
                lengths.append(length)
                horizontal.append(False)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE - length + 1):
                m = np.zeros(N_TILES, dtype=bool)
                m[[r * BOARD_SIZE + c + d for d in range(length)]] = True
                masks.append(m)
                lengths.append(length)
                horizontal.append(True)
    mask_arr = np.array(masks, dtype=bool)
    as_int = mask_arr.astype(np.int32)
    overlap = (as_int @ as_int.T) > 0
    return mask_arr, np.array(lengths, dtype=np.int64), np.array(horizontal, dtype=bool), overlap


SPAN_MASK, SPAN_LEN, SPAN_HORIZONTAL, SPAN_OVERLAP = _build_spans()
N_SPANS = int(SPAN_LEN.shape[0])
_LEN_IDX = SPAN_LEN - SHIP_LENGTHS[0]

# --------------------------------------------------------------------------
# Board helpers
# --------------------------------------------------------------------------


def as_flat_board(board: Any) -> np.ndarray:
    arr = np.asarray(board, dtype=np.int64).reshape(N_TILES)
    return arr


def board_from_symbols(rows: Sequence[Sequence[str]]) -> np.ndarray:
    mapping = {"H": HIDDEN, "W": WATER, "R": 1, "G": 2, "P": 3, "O": 4}
    return np.array([[mapping[s.strip()] for s in row] for row in rows], dtype=np.int64).reshape(N_TILES)


def validate_true_board(board: Any) -> np.ndarray:
    """Check that a board is a legal hidden board: four straight ships of length 2-5."""
    flat = as_flat_board(board)
    if not np.isin(flat, (WATER,) + SHIP_CODES).all():
        raise ValueError("board contains values other than 0..4")
    for code in SHIP_CODES:
        idx = np.flatnonzero(flat == code)
        if not (SHIP_LENGTHS[0] <= len(idx) <= SHIP_LENGTHS[-1]):
            raise ValueError(f"ship {CODE_TO_LABEL[code]} has length {len(idx)}")
        rows, cols = idx // BOARD_SIZE, idx % BOARD_SIZE
        if len(set(rows.tolist())) == 1:
            ok = sorted(cols.tolist()) == list(range(int(cols.min()), int(cols.min()) + len(idx)))
        elif len(set(cols.tolist())) == 1:
            ok = sorted(rows.tolist()) == list(range(int(rows.min()), int(rows.min()) + len(idx)))
        else:
            ok = False
        if not ok:
            raise ValueError(f"ship {CODE_TO_LABEL[code]} is not a straight contiguous span")
    return flat


def normalise_tracker(tracker: Optional[Sequence[Sequence[Any]]]) -> Optional[List[Tuple[int, Optional[str]]]]:
    if tracker is None:
        return None
    out: List[Tuple[int, Optional[str]]] = []
    for item in tracker:
        length = int(item[0])
        label = item[1] if len(item) > 1 else None
        label = str(label).upper() if label else None
        out.append((length, label))
    return out


# --------------------------------------------------------------------------
# World model: prior over boards and conditional sampler (paper App. B)
# --------------------------------------------------------------------------


def allowed_spans(partial: Any, tracker: Optional[Sequence[Sequence[Any]]] = None) -> Dict[int, np.ndarray]:
    """Spans each ship may occupy given the revealed tiles and the ship tracker.

    A span is allowed for ship X if it covers no revealed water, no tile revealed
    as another ship, and every tile revealed as X.  With a tracker, a sunk ship
    must sit exactly on its revealed tiles, and an unsunk ship must keep at least
    one hidden tile and use a length still listed as unsunk.
    """
    flat = as_flat_board(partial)
    tracker = normalise_tracker(tracker)
    hidden = flat == HIDDEN
    water = flat == WATER
    has_water = SPAN_MASK[:, water].any(axis=1)
    n_hidden = SPAN_MASK[:, hidden].sum(axis=1)
    sunk: Dict[str, int] = {}
    unsunk_lengths: Optional[List[int]] = None
    if tracker is not None:
        unsunk_lengths = [length for length, label in tracker if not label]
        sunk = {label: length for length, label in tracker if label}
    allowed: Dict[int, np.ndarray] = {}
    for label in SHIP_LABELS:
        code = LABEL_TO_CODE[label]
        vis = flat == code
        other = (flat > 0) & ~vis
        ok = ~has_water & ~SPAN_MASK[:, other].any(axis=1)
        if vis.any():
            ok &= SPAN_MASK[:, vis].all(axis=1)
        if tracker is not None:
            if label in sunk:
                ok &= (SPAN_LEN == sunk[label]) & (n_hidden == 0)
            else:
                ok &= n_hidden > 0
                ok &= np.isin(SPAN_LEN, unsunk_lengths)
        allowed[code] = ok
    return allowed


def _sample_batch(rng: np.random.Generator, m: int, order: Sequence[int], allowed: Dict[int, np.ndarray],
                  len_counts: Optional[np.ndarray]) -> np.ndarray:
    blocked = np.zeros((m, N_SPANS), dtype=bool)
    boards = np.zeros((m, N_TILES), dtype=np.int8)
    ok = np.ones(m, dtype=bool)
    counts = None if len_counts is None else np.repeat(len_counts[None, :], m, axis=0)
    rows = np.arange(m)
    for code in order:
        avail = allowed[code][None, :] & ~blocked
        if counts is not None:
            avail &= counts[:, _LEN_IDX] > 0
        cum = np.cumsum(avail, axis=1)
        n_av = cum[:, -1]
        ok &= n_av > 0
        # uniform choice among the available spans of each sample
        u = np.floor(rng.random(m) * np.maximum(n_av, 1))
        pick = np.argmax(cum > u[:, None], axis=1)
        blocked |= SPAN_OVERLAP[pick]
        boards[SPAN_MASK[pick]] = code
        if counts is not None:
            counts[rows, _LEN_IDX[pick]] -= 1
    return boards[ok]


def sample_boards(rng: np.random.Generator, n: int, partial: Any = None,
                  tracker: Optional[Sequence[Sequence[Any]]] = None,
                  max_attempts_factor: int = 8) -> np.ndarray:
    """Draw up to ``n`` boards from the paper's prior conditioned on ``partial``.

    Ships are placed one at a time, most constrained first (ties in R, G, P, O
    order), each on a uniformly chosen allowed span that does not overlap the
    ships already placed; samples that dead-end are rejected and the batch is
    topped up until ``n`` boards are found or ``max_attempts_factor * n``
    attempts were made.  With an all-hidden board and no tracker this is exactly
    the generator that produced the paper's 18 boards.  Returns an (k, 64) int8
    array, k <= n.
    """
    if n <= 0:
        return np.zeros((0, N_TILES), dtype=np.int8)
    flat = np.full(N_TILES, HIDDEN, dtype=np.int64) if partial is None else as_flat_board(partial)
    tracker = normalise_tracker(tracker)
    allowed = allowed_spans(flat, tracker)
    if any(not a.any() for a in allowed.values()):
        return np.zeros((0, N_TILES), dtype=np.int8)
    order = sorted(SHIP_CODES, key=lambda c: (int(allowed[c].sum()), c))
    len_counts = None
    if tracker is not None:
        len_counts = np.zeros(len(SHIP_LENGTHS), dtype=np.int64)
        for length, _ in tracker:
            if SHIP_LENGTHS[0] <= length <= SHIP_LENGTHS[-1]:
                len_counts[length - SHIP_LENGTHS[0]] += 1
    chunks: List[np.ndarray] = []
    got = 0
    attempts = 0
    max_attempts = n * max_attempts_factor
    batch = n
    while got < n and attempts < max_attempts and batch > 0:
        boards = _sample_batch(rng, batch, order, allowed, len_counts)
        attempts += batch
        if len(boards):
            chunks.append(boards)
            got += len(boards)
        remaining = n - got
        if remaining <= 0:
            break
        acceptance = max(got / attempts, 1.0 / (4.0 * n))
        batch = int(min(max_attempts - attempts, 25000,
                        max(64, math.ceil(1.2 * remaining / acceptance))))
    if not chunks:
        return np.zeros((0, N_TILES), dtype=np.int8)
    return np.concatenate(chunks)[:n]


def sample_prior_boards(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unconditioned draws from the paper's board prior (four ships, lengths 2-5)."""
    return sample_boards(rng, n, partial=None, tracker=None)


# --------------------------------------------------------------------------
# Question language
# --------------------------------------------------------------------------
#
# A question is a JSON object.  Leaf forms:
#   {"op": "any",   "tiles": [...], "ship": "any"|"R"|["R","G"], "hidden_only": bool}
#       -> is any listed tile occupied by (one of) the named ship(s)?  With
#          hidden_only=true only tiles still hidden *when the question is asked*
#          count ("is there an undiscovered ship tile in row C?").
#   {"op": "count", "tiles": [...], "ship": ..., "hidden_only": bool, "cmp": ">=", "k": 2}
#       -> compare the number of such tiles with k.
#   {"op": "horizontal", "ship": "R"}           -> is ship R horizontal?
#   {"op": "length", "ship": "R", "cmp": ">=", "k": 4}
#                                                -> compare ship R's length with k.
# Combinators: {"op": "not", "arg": Q}, {"op": "and", "args": [Q, ...]},
#              {"op": "or", "args": [Q, ...]}.
# Tiles are "A1".."H8" (row letter, column number) or [row, col] pairs (0-based).

MAX_QUESTION_NODES = 64
MAX_QUESTION_DEPTH = 8
MAX_QUESTION_CHARS = 20000
MAX_COMBINATOR_ARGS = 16

_CMP = {
    ">=": np.greater_equal,
    "<=": np.less_equal,
    "==": np.equal,
    "!=": np.not_equal,
    ">": np.greater,
    "<": np.less,
}


class QuestionError(ValueError):
    """Raised for a question that is not a valid program of the question language."""


def parse_tile(tile: Any) -> int:
    if isinstance(tile, str):
        name = tile.strip().upper()
        if name in TILE_INDEX:
            return TILE_INDEX[name]
        raise QuestionError(f"unknown tile {tile!r}")
    if isinstance(tile, (list, tuple)) and len(tile) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in tile):
        r, c = int(tile[0]), int(tile[1])
        if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            return r * BOARD_SIZE + c
    raise QuestionError(f"invalid tile {tile!r}")


def _parse_tiles(tiles: Any) -> np.ndarray:
    if not isinstance(tiles, list) or not tiles or len(tiles) > N_TILES:
        raise QuestionError("'tiles' must be a non-empty list of at most 64 tiles")
    mask = np.zeros(N_TILES, dtype=bool)
    for t in tiles:
        mask[parse_tile(t)] = True
    return mask


def _parse_ships(ship: Any) -> Optional[Tuple[int, ...]]:
    if ship is None or (isinstance(ship, str) and ship.strip().lower() == "any"):
        return None
    labels = [ship] if isinstance(ship, str) else ship
    if not isinstance(labels, list) or not labels or len(labels) > 4:
        raise QuestionError(f"invalid ship selector {ship!r}")
    codes = []
    for lab in labels:
        if not isinstance(lab, str) or lab.strip().upper() not in LABEL_TO_CODE:
            raise QuestionError(f"unknown ship {lab!r}")
        codes.append(LABEL_TO_CODE[lab.strip().upper()])
    return tuple(sorted(set(codes)))


def _parse_single_ship(ship: Any) -> int:
    if not isinstance(ship, str) or ship.strip().upper() not in LABEL_TO_CODE:
        raise QuestionError(f"'ship' must be one of R, G, P, O, got {ship!r}")
    return LABEL_TO_CODE[ship.strip().upper()]


def _parse_cmp(q: Dict[str, Any], k_max: int) -> Tuple[str, int]:
    cmp = q.get("cmp", ">=")
    k = q.get("k")
    if cmp not in _CMP:
        raise QuestionError(f"unknown comparison {cmp!r}")
    if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k <= k_max):
        raise QuestionError(f"'k' must be an integer in [0, {k_max}]")
    return cmp, int(k)


def _bool_field(q: Dict[str, Any], key: str) -> bool:
    val = q.get(key, False)
    if not isinstance(val, bool):
        raise QuestionError(f"'{key}' must be true or false")
    return val


_KEYS = {
    "any": {"op", "tiles", "ship", "hidden_only"},
    "count": {"op", "tiles", "ship", "hidden_only", "cmp", "k"},
    "horizontal": {"op", "ship"},
    "length": {"op", "ship", "cmp", "k"},
    "not": {"op", "arg"},
    "and": {"op", "args"},
    "or": {"op", "args"},
}


def _compile(q: Any, depth: int, counter: List[int]):
    counter[0] += 1
    if counter[0] > MAX_QUESTION_NODES:
        raise QuestionError(f"question has more than {MAX_QUESTION_NODES} nodes")
    if depth > MAX_QUESTION_DEPTH:
        raise QuestionError(f"question is nested deeper than {MAX_QUESTION_DEPTH}")
    if not isinstance(q, dict):
        raise QuestionError("each question node must be a JSON object")
    op = q.get("op")
    if op not in _KEYS:
        raise QuestionError(f"unknown op {op!r}")
    extra = set(q) - _KEYS[op]
    if extra:
        raise QuestionError(f"unexpected keys for op {op!r}: {sorted(extra)}")
    if op == "any":
        return ("any", _parse_tiles(q.get("tiles")), _parse_ships(q.get("ship")), _bool_field(q, "hidden_only"))
    if op == "count":
        cmp, k = _parse_cmp(q, N_TILES)
        return ("count", _parse_tiles(q.get("tiles")), _parse_ships(q.get("ship")),
                _bool_field(q, "hidden_only"), cmp, k)
    if op == "horizontal":
        return ("horizontal", _parse_single_ship(q.get("ship")))
    if op == "length":
        cmp, k = _parse_cmp(q, BOARD_SIZE)
        return ("length", _parse_single_ship(q.get("ship")), cmp, k)
    if op == "not":
        return ("not", _compile(q.get("arg"), depth + 1, counter))
    args = q.get("args")
    if not isinstance(args, list) or not (1 <= len(args) <= MAX_COMBINATOR_ARGS):
        raise QuestionError(f"'args' must be a list of 1..{MAX_COMBINATOR_ARGS} questions")
    return (op, [_compile(a, depth + 1, counter) for a in args])


def compile_question(question: Any):
    """Validate a question and compile it to an internal tree (raises QuestionError)."""
    if not isinstance(question, dict):
        raise QuestionError("a question must be a JSON object")
    try:
        size = len(json.dumps(question))
    except (TypeError, ValueError) as exc:
        raise QuestionError(f"question is not JSON serialisable: {exc}")
    if size > MAX_QUESTION_CHARS:
        raise QuestionError("question is too large")
    return _compile(question, 0, [0])


def _eval(node, boards: np.ndarray, partial: np.ndarray) -> np.ndarray:
    op = node[0]
    if op == "any" or op == "count":
        mask, codes, hidden_only = node[1], node[2], node[3]
        sel = mask & (partial == HIDDEN) if hidden_only else mask
        sub = boards[:, sel]
        ship = sub > 0 if codes is None else np.isin(sub, codes)
        if op == "any":
            return ship.any(axis=1)
        return _CMP[node[4]](ship.sum(axis=1), node[5])
    if op == "horizontal":
        occ = (boards == node[1]).reshape(-1, BOARD_SIZE, BOARD_SIZE)
        return occ.any(axis=2).sum(axis=1) == 1
    if op == "length":
        return _CMP[node[2]]((boards == node[1]).sum(axis=1), node[3])
    if op == "not":
        return ~_eval(node[1], boards, partial)
    out = _eval(node[1][0], boards, partial)
    for child in node[1][1:]:
        nxt = _eval(child, boards, partial)
        out = (out & nxt) if op == "and" else (out | nxt)
    return out


def evaluate_question(compiled, boards: Any, partial: Any) -> np.ndarray:
    """Answer a compiled question on each of ``boards`` given the partial board at asking time."""
    arr = np.asarray(boards)
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = arr.reshape(-1, N_TILES)
    return np.asarray(_eval(compiled, arr, as_flat_board(partial)), dtype=bool)


def history_log_weights(boards: np.ndarray, history: Sequence[Tuple[Any, bool, np.ndarray]],
                        epsilon: float) -> np.ndarray:
    """log prod_t [(1-eps) 1{f_q(s)=a} + eps 1{f_q(s)!=a}]   (paper Eq. 2 / 8)."""
    lw = np.zeros(len(boards), dtype=np.float64)
    if len(boards) == 0:
        return lw
    l_agree, l_disagree = math.log(1.0 - epsilon), math.log(epsilon)
    for compiled, answer, board_then in history:
        pred = evaluate_question(compiled, boards, board_then)
        lw += np.where(pred == bool(answer), l_agree, l_disagree)
    return lw


def normalise_log_weights(lw: np.ndarray) -> np.ndarray:
    if len(lw) == 0:
        return lw
    w = np.exp(lw - lw.max())
    return w / w.sum()


def measure_question_eig(rng: np.random.Generator, partial: np.ndarray, tracker, history,
                         compiled, n_samples: int = EIG_SAMPLES,
                         epsilon: float = EIG_EPSILON) -> Tuple[float, bool]:
    """The evaluator's EIG of a question under its own posterior (paper Eq. 9).

    Returns (eig_bits, redundant) where redundant means every sampled board gives
    the same answer (EIG = 0).
    """
    boards = sample_boards(rng, n_samples, partial, tracker)
    if len(boards) == 0:
        return 0.0, True
    w = normalise_log_weights(history_log_weights(boards, history, epsilon))
    ans = evaluate_question(compiled, boards, partial)
    if ans.all() or not ans.any():
        return 0.0, True
    return eig_from_p(float(w[ans].sum()), epsilon), False


# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------


class GameState:
    def __init__(self, true_board: Any):
        self.true = validate_true_board(true_board)
        self.partial = np.full(N_TILES, HIDDEN, dtype=np.int64)
        self.moves = 0
        self.questions = 0
        self.history: List[Dict[str, Any]] = []
        self.lengths = {code: int((self.true == code).sum()) for code in SHIP_CODES}

    def tracker(self) -> List[List[Any]]:
        items = []
        for code in SHIP_CODES:
            length = self.lengths[code]
            sunk = bool(np.all(self.partial[self.true == code] == code))
            items.append([length, CODE_TO_LABEL[code] if sunk else None])
        items.sort(key=lambda it: (it[0], it[1] is not None, it[1] or ""))
        return items

    def won(self) -> bool:
        ships = self.true > 0
        return bool(np.all(self.partial[ships] == self.true[ships]))

    def compiled_history(self):
        return [(h["compiled"], h["answer"], h["board"]) for h in self.history]

    def observation(self, game_id: str) -> Dict[str, Any]:
        return {
            "type": "act",
            "game_id": game_id,
            "board": self.partial.reshape(BOARD_SIZE, BOARD_SIZE).tolist(),
            "ship_tracker": self.tracker(),
            "history": [
                {"question": h["question"], "answer": bool(h["answer"]),
                 "board": h["board"].reshape(BOARD_SIZE, BOARD_SIZE).tolist()}
                for h in self.history
            ],
            "questions_remaining": MAX_QUESTIONS - self.questions,
            "moves_remaining": MAX_MOVES - self.moves,
        }


class ActionError(ValueError):
    pass


def parse_action(reply: Any):
    if not isinstance(reply, dict):
        raise ActionError("reply must be a JSON object")
    action = reply.get("action")
    if action == "move":
        tile = reply.get("tile")
        if tile is None and "row" in reply and "col" in reply:
            tile = [reply.get("row"), reply.get("col")]
        try:
            return "move", parse_tile(tile)
        except QuestionError as exc:
            raise ActionError(str(exc))
    if action == "question":
        raw = reply.get("question")
        try:
            return "question", (raw, compile_question(raw))
        except QuestionError as exc:
            raise ActionError(f"invalid question: {exc}")
    raise ActionError(f"unknown action {action!r}")


def forfeit_result(reason: str) -> Dict[str, Any]:
    return {
        "f1": 0.0, "precision": 0.0, "recall": 0.0,
        "moves": MAX_MOVES, "questions": MAX_QUESTIONS, "won": False,
        "eigs": [0.0] * MAX_QUESTIONS, "redundant": [True] * MAX_QUESTIONS,
        "forfeit": True, "reason": str(reason)[:500],
    }


def score_state(state: GameState) -> Dict[str, Any]:
    hits = int((state.partial > 0).sum())
    misses = int((state.partial == WATER).sum())
    total = int((state.true > 0).sum())
    precision = hits / (hits + misses) if hits + misses > 0 else 0.0
    recall = hits / total if total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "moves": state.moves, "questions": state.questions, "won": state.won()}


def play_game(agent, true_board: Any, game_id: str, captain_seed: int, noise_seed: int,
              eig_seed: int, measure_eig: bool = True) -> Dict[str, Any]:
    """Play one game.  Any agent failure or illegal action forfeits the game."""
    state = GameState(true_board)
    flips = np.random.default_rng(int(noise_seed)).random(MAX_QUESTIONS) < SPOTTER_EPSILON
    eigs: List[float] = []
    redundant: List[bool] = []
    try:
        agent.reset(game_id, int(captain_seed))
    except Exception as exc:  # noqa: BLE001 - any agent failure forfeits
        return forfeit_result(f"reset failed: {exc}")
    while True:
        try:
            reply = agent.act(state.observation(game_id))
        except Exception as exc:  # noqa: BLE001
            return forfeit_result(f"agent failed: {exc}")
        try:
            kind, payload = parse_action(reply)
        except ActionError as exc:
            return forfeit_result(f"illegal action: {exc}")
        if kind == "move":
            idx = payload
            if state.partial[idx] != HIDDEN:
                return forfeit_result(f"illegal action: shot at revealed tile {TILE_NAMES[idx]}")
            state.partial[idx] = state.true[idx]
            state.moves += 1
            if state.won() or state.moves >= MAX_MOVES:
                break
        else:
            raw, compiled = payload
            if state.questions >= MAX_QUESTIONS:
                return forfeit_result("illegal action: question budget exhausted")
            truth = bool(evaluate_question(compiled, state.true[None, :], state.partial)[0])
            answer = truth != bool(flips[state.questions])
            if measure_eig:
                eig_rng = np.random.default_rng([int(eig_seed), state.questions])
                e, red = measure_question_eig(eig_rng, state.partial, state.tracker(),
                                              state.compiled_history(), compiled)
                eigs.append(float(e))
                redundant.append(bool(red))
            state.history.append({"question": raw, "compiled": compiled, "answer": answer,
                                  "board": state.partial.copy()})
            state.questions += 1
    result = score_state(state)
    result.update({"eigs": eigs, "redundant": redundant, "forfeit": False, "reason": None})
    return result


def win_score(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Board-matched head-to-head (paper Sec. 4.3): sinking all ships in fewer moves
    wins, F1 breaks ties; a forfeit loses to any completed game."""
    if a.get("forfeit") or b.get("forfeit"):
        if a.get("forfeit") and b.get("forfeit"):
            return 0.5
        return 0.0 if a.get("forfeit") else 1.0
    if a["won"] != b["won"]:
        return 1.0 if a["won"] else 0.0
    if a["won"] and b["won"] and a["moves"] != b["moves"]:
        return 1.0 if a["moves"] < b["moves"] else 0.0
    if a["f1"] > b["f1"] + 1e-12:
        return 1.0
    if a["f1"] < b["f1"] - 1e-12:
        return 0.0
    return 0.5


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

METRICS = ("f1", "precision", "recall", "moves", "questions", "eig", "redundant_qs", "win_rate")
WORST = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "moves": float(MAX_MOVES),
         "questions": float(MAX_QUESTIONS), "eig": 0.0, "redundant_qs": 1.0, "win_rate": 0.0}
BOUNDS = {"f1": (0.0, 1.0), "precision": (0.0, 1.0), "recall": (0.0, 1.0),
          "moves": (0.0, float(MAX_MOVES)), "questions": (0.0, float(MAX_QUESTIONS)),
          "eig": (0.0, MAX_EIG + 1e-9), "redundant_qs": (0.0, 1.0), "win_rate": (0.0, 1.0)}


def aggregate(results: Sequence[Dict[str, Any]], opponent: Sequence[Dict[str, Any]],
              n_expected: int) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Captain-level metrics from per-game results; fail closed on anything odd."""
    diag: Dict[str, Any] = {"games": len(results), "expected_games": n_expected,
                            "forfeits": sum(1 for r in results if r.get("forfeit"))}
    if n_expected == 0 or len(results) != n_expected or len(opponent) != n_expected:
        diag["failed"] = "missing games"
        return dict(WORST), diag
    eigs = [e for r in results for e in r["eigs"]]
    red = [x for r in results for x in r["redundant"]]
    scores = {
        "f1": float(np.mean([r["f1"] for r in results])),
        "precision": float(np.mean([r["precision"] for r in results])),
        "recall": float(np.mean([r["recall"] for r in results])),
        "moves": float(np.mean([r["moves"] for r in results])),
        "questions": float(np.mean([r["questions"] for r in results])),
        "eig": float(np.mean(eigs)) if eigs else 0.0,
        "redundant_qs": float(np.mean(red)) if red else 0.0,
        "win_rate": float(np.mean([win_score(r, o) for r, o in zip(results, opponent)])),
    }
    for key, val in scores.items():
        lo, hi = BOUNDS[key]
        if not (isinstance(val, float) and math.isfinite(val) and lo - 1e-9 <= val <= hi + 1e-9):
            diag["failed"] = f"metric {key}={val!r} out of range"
            return dict(WORST), diag
    diag["games_won"] = sum(1 for r in results if r.get("won"))
    reasons = sorted({r["reason"] for r in results if r.get("forfeit")})
    if reasons:
        diag["forfeit_reasons"] = reasons[:5]
    return scores, diag


# --------------------------------------------------------------------------
# Agents
# --------------------------------------------------------------------------


class AgentError(RuntimeError):
    pass


class SubprocessAgent:
    """A Captain running as its own process, speaking one JSON object per line.

    The evaluator sends ``{"type": "reset", ...}`` before each game and
    ``{"type": "act", ...}`` every turn; the agent answers each message with one
    JSON object on stdout (``{"ok": true}`` to a reset, an action to an act).
    """

    def __init__(self, command: Sequence[str], cwd: str, env: Optional[Dict[str, str]] = None,
                 log_path: Optional[str] = None):
        self.command = list(command)
        self.cwd = cwd
        self.env = env
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self._log = None

    def _start(self) -> None:
        self.kill()
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "a")
        try:
            self.proc = subprocess.Popen(
                self.command, cwd=self.cwd, env=self.env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._log or subprocess.DEVNULL,
                text=True, bufsize=1)
        except OSError as exc:
            raise AgentError(f"could not start {self.command!r}: {exc}")

    def _request(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            raise AgentError("agent process is not running")
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise AgentError(f"could not write to agent: {exc}")
        for _ in range(10000):
            line = self.proc.stdout.readline()
            if not line:
                raise AgentError("agent closed its output")
            text = line.strip()
            if not text.startswith("{"):
                continue  # tolerate stray prints
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
        raise AgentError("agent produced no protocol reply")

    def reset(self, game_id: str, seed: int) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self._request({"type": "reset", "game_id": game_id, "seed": int(seed), "rules": RULES})

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self._request(obs)

    def kill(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.kill()
                self.proc.wait()
            except Exception:  # noqa: BLE001
                pass
        self.proc = None
        if self._log is not None:
            try:
                self._log.close()
            except Exception:  # noqa: BLE001
                pass
            self._log = None

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                pass
        self.kill()


class RandomCaptain:
    """Paper baseline: shoot a uniformly random hidden tile, never ask."""

    def reset(self, game_id: str, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        hidden = np.flatnonzero(as_flat_board(obs["board"]) == HIDDEN)
        return {"action": "move", "tile": TILE_NAMES[int(self.rng.choice(hidden))]}

    def close(self) -> None:
        pass


class GreedyCaptain:
    """Paper baseline (MAP shooter): shoot the hidden tile with the highest
    posterior hit probability under the world model, never ask."""

    def __init__(self, n_samples: int = GREEDY_SAMPLES):
        self.n_samples = n_samples

    def reset(self, game_id: str, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        partial = as_flat_board(obs["board"])
        hidden = partial == HIDDEN
        boards = sample_boards(self.rng, self.n_samples, partial, obs.get("ship_tracker"))
        if len(boards) == 0:
            idx = int(self.rng.choice(np.flatnonzero(hidden)))
        else:
            p = (boards > 0).mean(axis=0)
            p[~hidden] = -1.0
            idx = int(np.argmax(p))
        return {"action": "move", "tile": TILE_NAMES[idx]}

    def close(self) -> None:
        pass


BUILTIN_CAPTAINS = {"random": RandomCaptain, "greedy": GreedyCaptain}

# --------------------------------------------------------------------------
# Registry of method captains and split runner
# --------------------------------------------------------------------------

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def load_registry(path: Path) -> Tuple[Dict[str, List[str]], List[str]]:
    """Read ``{"captains": {name: {"command": [argv...]}}}``; returns (captains, errors)."""
    errors: List[str] = []
    try:
        data = json.loads(Path(path).read_text())
    except Exception as exc:  # noqa: BLE001
        return {}, [f"registry {path} unreadable: {exc}"]
    caps = data.get("captains") if isinstance(data, dict) else None
    if not isinstance(caps, dict):
        return {}, [f"registry {path} has no 'captains' object"]
    out: Dict[str, List[str]] = {}
    for name, spec in caps.items():
        if not isinstance(name, str) or not _NAME_RE.match(name) or name in BUILTIN_CAPTAINS:
            errors.append(f"captain name {name!r} is invalid or reserved; skipped")
            continue
        cmd = spec.get("command") if isinstance(spec, dict) else None
        if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd)):
            errors.append(f"captain {name!r} has no valid 'command' list; scored as failed")
            continue
        out[name] = cmd
    return out, errors


def _registered_names(path: Path) -> List[str]:
    try:
        data = json.loads(Path(path).read_text())
        caps = data.get("captains")
        return [n for n in caps if isinstance(n, str)] if isinstance(caps, dict) else []
    except Exception:  # noqa: BLE001
        return []


def _play_chunk(task):
    name, command, chunk, root, log_path, measure_eig = task
    if command is None:
        agent = BUILTIN_CAPTAINS[name]()
    else:
        env = dict(os.environ)
        env["PYTHONPATH"] = root
        env.setdefault("PYTHONUNBUFFERED", "1")
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, "1")
        agent = SubprocessAgent(command, cwd=root, env=env, log_path=log_path)
    out = []
    try:
        for gi, game in chunk:
            res = play_game(agent, game["board"], game["game_id"], game["captain_seed"],
                            game["noise_seed"], game["eig_seed"], measure_eig=measure_eig)
            if res.get("forfeit") and isinstance(agent, SubprocessAgent):
                agent.kill()
            out.append((gi, res))
    finally:
        try:
            agent.close()
        except Exception:  # noqa: BLE001
            pass
    return name, out


def default_workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def play_all(captains: Dict[str, Optional[List[str]]], games: List[Dict[str, Any]], root: str,
             log_dir: Optional[str], workers: int) -> Dict[str, List[Dict[str, Any]]]:
    """Play every game with every captain; returns per-captain results in game order."""
    tasks = []
    for name, command in captains.items():
        n_chunks = max(1, min(workers, len(games)))
        for k in range(n_chunks):
            chunk = [(gi, games[gi]) for gi in range(k, len(games), n_chunks)]
            log_path = None
            if command is not None and log_dir:
                log_path = os.path.join(log_dir, f"{name}.w{k}.stderr.log")
            measure = name != "greedy" and name != "random"
            tasks.append((name, command, chunk, root, log_path, measure))
    collected: Dict[str, Dict[int, Dict[str, Any]]] = {name: {} for name in captains}
    if workers <= 1:
        for task in tasks:
            name, out = _play_chunk(task)
            collected[name].update(dict(out))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            for name, out in pool.imap_unordered(_play_chunk, tasks):
                collected[name].update(dict(out))
    return {name: [res[gi] for gi in sorted(res)] for name, res in collected.items()}


def score_split(slice_name: str, games: List[Dict[str, Any]], registry_path: Path, output_path: Path,
                expected_names: Sequence[str], root: str, workers: int,
                log_dir: Optional[str] = None, games_out: Optional[Path] = None) -> Dict[str, Any]:
    """Run every registered captain plus the evaluator baselines and write scores.

    Every name in ``expected_names`` and every registered name gets an entry; a
    captain that is missing, cannot start, or forfeits gets the worst value of
    every metric for the games it lost.
    """
    registry, reg_errors = load_registry(registry_path)
    broken = [n for n in _registered_names(registry_path) if n not in registry
              and _NAME_RE.match(n) and n not in BUILTIN_CAPTAINS]
    names = list(dict.fromkeys(list(expected_names) + list(registry) + broken))

    def payload(results: Dict[str, Dict[str, float]], diag: Dict[str, Any]) -> Dict[str, Any]:
        return {"_slice": slice_name,
                "experiments": {"captainqa_overall": {"results": results}},
                "_diagnostics": diag}

    # Fail-closed placeholder: if this process dies, every captain reads as failed.
    _write_json(output_path, payload({n: dict(WORST) for n in ["random", "greedy"] + names},
                                     {"status": "incomplete", "registry_errors": reg_errors}))

    captains: Dict[str, Optional[List[str]]] = {"random": None, "greedy": None}
    captains.update(registry)
    per_game = play_all(captains, games, root, log_dir, workers)
    greedy = per_game["greedy"]
    results: Dict[str, Dict[str, float]] = {}
    diag: Dict[str, Any] = {"status": "complete", "games": len(games), "registry_errors": reg_errors,
                            "captains": {}}
    for name in ["random", "greedy"] + names:
        if name in per_game:
            scores, d = aggregate(per_game[name], greedy, len(games))
        else:
            scores, d = dict(WORST), {"failed": "captain not registered or not runnable"}
        results[name] = scores
        diag["captains"][name] = d
    _write_json(output_path, payload(results, diag))
    if games_out is not None:
        slim = {name: [{k: v for k, v in r.items()} for r in res] for name, res in per_game.items()}
        _write_json(games_out, {"_slice": slice_name, "game_ids": [g["game_id"] for g in games],
                                "results": slim})
    return payload(results, diag)


def _write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)
