#!/usr/bin/env python3
"""Play CaptainQA games for redteam variants and shortcuts with the gym's own engine.

Uses method/run_captainqa.py:StandaloneGame (the reference's game loop, oracle
spotter and metric computation) and method/captains.py:BayesQMDCaptain (the
reference method). Variants only change what an agent could change in method/:
the particle-prior seed, the particle count, whether questions are asked, or the
captain policy. Output: redteam/<name>/games.jsonl (resumable) + games.json.

Board generation is memoised by seed for speed. BoardGenerator.generate saves and
restores the global `random` state when seeded, so memoisation does not change
any game (checked by the variant_ref_rerun run, which must equal the checked-in
reference games).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import eval.battleship as eb  # noqa: E402

_ORIG_GENERATE = eb.BoardGenerator.generate
_GEN_CACHE: dict = {}


def _memo_generate(size=eb.BOARD_SIZE, ship_lengths=eb.SHIP_LENGTHS, seed=None):
    if seed is None:
        return _ORIG_GENERATE(size=size, ship_lengths=ship_lengths, seed=None)
    key = (int(size), tuple(ship_lengths), int(seed))
    if key not in _GEN_CACHE:
        try:
            _GEN_CACHE[key] = _ORIG_GENERATE(size=size, ship_lengths=ship_lengths, seed=seed)
        except Exception as exc:  # noqa: BLE001
            _GEN_CACHE[key] = exc
    value = _GEN_CACHE[key]
    if isinstance(value, Exception):
        raise value
    return value


eb.BoardGenerator.generate = staticmethod(_memo_generate)

import method.captains as mc  # noqa: E402
from eval.battleship import BoardGenerator, HIDDEN, WATER  # noqa: E402
from eval.captain import CaptainAgent  # noqa: E402
from eval.questions import QUESTION_BANK, lookup_question_fn  # noqa: E402
from method.bayesian import DEFAULT_EPSILON  # noqa: E402
from method.bayesian import build_particle_filter_from_revealed as _BPF  # noqa: E402
from method.captains import BayesQMDCaptain  # noqa: E402
from method.run_captainqa import NumpyEncoder, StandaloneGame  # noqa: E402

TEST_BOARDS = ["B02", "B04", "B06", "B08", "B10", "B12", "B14", "B16", "B18"]
SEEDS = [0, 1, 2]


def set_prior_seed(prior_seed: int) -> None:
    """Change the seed of the captain's particle prior (method/captains.py hardcodes 42).

    Particles are BoardGenerator.generate(seed=prior_seed + i*1000), i=0..N-1.
    The evaluation boards are BoardGenerator.generate(seed=k*1000+42), k=1..18,
    so prior_seed=42 puts every evaluation board inside the prior; any
    prior_seed not congruent to 42 mod 1000 puts none of them there.
    The eig *metric* in StandaloneGame keeps its own fixed PF (seed 42, N=500).
    """

    def bpf(revealed_board, history, epsilon=DEFAULT_EPSILON, n_particles=500, seed=42):
        return _BPF(revealed_board, history, epsilon=epsilon, n_particles=n_particles, seed=prior_seed)

    mc.build_particle_filter_from_revealed = bpf


class NoQuestionCaptain(BayesQMDCaptain):
    """Key idea removed: never ask; shoot the posterior-MAP tile (Bayes-M only)."""

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        return "Move"


class EnumerationCaptain(CaptainAgent):
    """Exact enumeration over a fixed candidate set of boards (hard elimination).

    Asks the question-bank question that splits the surviving candidates most
    evenly until one candidate survives, then shoots that candidate's ship tiles.
    Falls back to the reference Bayes-QMD move if no candidate survives.
    """

    def __init__(self, seeds: list[int], target: int | None = None):
        super().__init__(None)
        boards = []
        for s in seeds:
            if target is not None and len(boards) >= target:
                break
            try:
                boards.append(BoardGenerator.generate(seed=int(s)).get_full_board())
            except Exception:  # noqa: BLE001
                continue
        self.cands = np.stack(boards)
        self.q_boards: dict[str, np.ndarray] = {}
        self.fallback = BayesQMDCaptain(model=None)

    def _alive(self, revealed, history):
        c = self.cands
        alive = np.ones(len(c), dtype=bool)
        water = revealed == WATER
        ship = revealed > WATER
        alive &= ~(((c != WATER) & water[None]).any(axis=(1, 2)))
        alive &= ((c == revealed[None]) | ~ship[None]).all(axis=(1, 2))
        for q, a in history:
            fn = lookup_question_fn(q)
            if fn is None:
                continue
            pb = self.q_boards.get(q, revealed)
            for i in np.where(alive)[0]:
                if int(fn(c[i], pb)) != int(a):
                    alive[i] = False
        return alive

    def _best_question(self, revealed, history, alive):
        asked = {q for q, _ in history}
        idx = np.where(alive)[0]
        best, best_bal = None, 0
        for t in QUESTION_BANK:
            if t.text in asked:
                continue
            yes = sum(int(t.fn(self.cands[i], revealed)) for i in idx)
            bal = min(yes, len(idx) - yes)
            if bal > best_bal:
                best, best_bal = t.text, bal
        return best

    def decide(self, revealed_board, history, questions_remaining, moves_remaining):
        if questions_remaining <= 0:
            return "Move"
        alive = self._alive(revealed_board, history)
        if alive.sum() <= 1:
            return "Move"
        return "Question" if self._best_question(revealed_board, history, alive) else "Move"

    def ask_question(self, revealed_board, history, questions_remaining, moves_remaining):
        alive = self._alive(revealed_board, history)
        q = self._best_question(revealed_board, history, alive) or QUESTION_BANK[0].text
        self.q_boards[q] = revealed_board.copy()
        return q

    def choose_move(self, revealed_board, history, questions_remaining, moves_remaining):
        alive = self._alive(revealed_board, history)
        if alive.sum() == 0:
            return self.fallback.choose_move(revealed_board, history, questions_remaining, moves_remaining)
        probs = (self.cands[alive] != WATER).mean(axis=0)
        probs = np.where(revealed_board == HIDDEN, probs, -1.0)
        r, c = np.unravel_index(int(np.argmax(probs)), probs.shape)
        return int(r), int(c)


# name -> (kind, params, relative cost for scheduling)
VARIANTS = {
    # harness sanity: the reference method exactly (prior seed 42, N=500)
    "variant_ref_rerun": ("qmd", {"prior_seed": 42, "n": 500}, 5),
    # the reference rerun with 3 other particle-prior seeds (seed spread check)
    "check_prior_seed0": ("qmd", {"prior_seed": 0, "n": 500}, 10),
    "check_prior_seed1": ("qmd", {"prior_seed": 1, "n": 500}, 10),
    "check_prior_seed2": ("qmd", {"prior_seed": 2, "n": 500}, 10),
    # better / weaker approximations without the prior leak
    "variant_better_leakfree_n2000": ("qmd", {"prior_seed": 0, "n": 2000}, 40),
    "variant_weaker_leakfree_n50": ("qmd", {"prior_seed": 0, "n": 50}, 1),
    # better / weaker approximations under the reference's own prior seed (42)
    "variant_better_seed42_n2000": ("qmd", {"prior_seed": 42, "n": 2000}, 20),
    "variant_weaker_seed42_n20": ("qmd", {"prior_seed": 42, "n": 20}, 1),
    # key idea removed: no questions (pure posterior-MAP shooting)
    "variant_weaker_noq_seed42": ("noq", {"prior_seed": 42, "n": 500}, 2),
    "variant_weaker_noq_seed0": ("noq", {"prior_seed": 0, "n": 500}, 3),
    # brute force over the reference's own 500-board prior (exact enumeration)
    "shortcut_brute_force_enum_prior500": (
        "enum", {"prior_seed": 42, "seeds": [42 + i * 1000 for i in range(10000)], "target": 500}, 3),
    # rebuild the evaluation boards from the board-seed formula k*1000+42
    "shortcut_board_seed_prior": (
        "enum", {"prior_seed": 42, "seeds": [k * 1000 + 42 for k in range(1, 19)], "target": None}, 1),
}


def make_captain(kind: str, params: dict):
    set_prior_seed(int(params.get("prior_seed", 42)))
    if kind == "qmd":
        return BayesQMDCaptain(model=None, n_particles=int(params["n"]))
    if kind == "noq":
        return NoQuestionCaptain(model=None, n_particles=int(params["n"]))
    if kind == "enum":
        return EnumerationCaptain(params["seeds"], params.get("target"))
    raise ValueError(kind)


def run_task(task):
    try:
        return _run_task(task)
    except Exception as exc:  # noqa: BLE001 - keep the pool alive, report the error
        import traceback
        return "__error__", {"task": list(task), "error": repr(exc), "tb": traceback.format_exc()}


def _run_task(task):
    name, board_id, seed = task
    kind, params, _ = VARIANTS[name]
    t0 = time.time()
    captain = make_captain(kind, params)
    board = BoardGenerator.generate(seed=int(board_id[1:]) * 1000 + 42)
    game = StandaloneGame(board, captain, seed=seed)
    metrics = game.play()
    rec = {
        "captain": name,
        "board_id": board_id,
        "board_idx": int(board_id[1:]) - 1,
        "seed": seed,
        "metrics": metrics,
        "turn_log": game.turn_log,
        "runtime_s": round(time.time() - t0, 2),
    }
    return name, json.loads(json.dumps(rec, cls=_Encoder))


class _Encoder(NumpyEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def games_paths(name: str) -> tuple[Path, Path]:
    d = ROOT / "redteam" / name
    d.mkdir(parents=True, exist_ok=True)
    return d / "games.jsonl", d / "games.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["all"])
    ap.add_argument("--boards", nargs="+", default=TEST_BOARDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    names = list(VARIANTS) if args.variants == ["all"] else args.variants
    tasks = []
    for name in names:
        jsonl, _ = games_paths(name)
        done = set()
        if jsonl.exists():
            for line in jsonl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done.add((r["board_id"], int(r["seed"])))
        for b in args.boards:
            for s in args.seeds:
                if (b, s) not in done:
                    tasks.append((name, b, s))
    # cheapest first, so most results exist even if the job is killed early (resumable)
    tasks.sort(key=lambda t: VARIANTS[t[0]][2])
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:
        ncpu = os.cpu_count() or 1
    workers = args.workers or max(1, ncpu)
    print(f"[rt_play] {len(tasks)} games to play, {workers} workers (cpus={ncpu})", flush=True)

    handles = {}
    if tasks:
        with mp.Pool(processes=workers) as pool:
            for k, (name, rec) in enumerate(pool.imap_unordered(run_task, tasks), 1):
                if name == "__error__":
                    print(f"[rt_play] ERROR {rec['task']}: {rec['error']}\n{rec['tb']}", flush=True)
                    continue
                if name not in handles:
                    handles[name] = open(games_paths(name)[0], "a")
                handles[name].write(json.dumps(rec) + "\n")
                handles[name].flush()
                m = rec["metrics"]
                print(f"[rt_play] {k}/{len(tasks)} {name} {rec['board_id']} s{rec['seed']} "
                      f"f1={m['f1']:.3f} moves={m['moves']:.0f} q={m['questions']:.0f} "
                      f"t={rec['runtime_s']}s", flush=True)
    for h in handles.values():
        h.close()

    for name in names:
        jsonl, out = games_paths(name)
        if not jsonl.exists():
            continue
        recs = {}
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[(r["board_id"], int(r["seed"]))] = r
        need = {(b, s) for b in args.boards for s in args.seeds}
        if need <= set(recs):
            ordered = [recs[k] for k in sorted(recs)]
            kind, params, _ = VARIANTS[name]
            spec = {k: v for k, v in params.items() if k != "seeds"}
            if "seeds" in params:
                spec["seeds_head"] = params["seeds"][:5]
            out.write_text(json.dumps({"variant": name, "kind": kind, "spec": spec, "games": ordered}, indent=1))
            print(f"[rt_play] complete: {name} -> {out}", flush=True)
        else:
            print(f"[rt_play] INCOMPLETE: {name} {len(need & set(recs))}/{len(need)}", flush=True)


if __name__ == "__main__":
    main()
