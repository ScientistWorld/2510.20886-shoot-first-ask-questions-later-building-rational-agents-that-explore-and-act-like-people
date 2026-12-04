"""Bayesian Captain strategies of the paper (Sec. 3.1, App. B).

* Belief: per-turn sequential Monte Carlo approximation of pi_t(s) =
  Pr(S = s | x, H_1:t).  Each turn N boards are drawn from the board prior
  conditioned on the revealed board x and the ship tracker (the paper's
  FastSampler, provided by ``eval.engine.sample_boards``), then weighted by the
  noisy-answer likelihood of every question asked so far,
  w_j  prop.  prod_t [(1-eps) 1{f_q(s_j) = a_t} + eps 1{f_q(s_j) != a_t}]   (Eq. 2/8).
* M_Bayes: shoot argmax_u p_hit(u) = sum_j w_j 1{u holds a ship in s_j}   (Eq. 6).
* Q_Bayes: sample k candidate questions and ask the one with the highest
  EIG_eps(q) = H_b(eps + (1-2eps) p_t) - H_b(eps)                          (Eq. 4/5/9).
* D_Bayes: ask the best question iff gamma * E_a[max_u p_hit after answer a]
  > max_u p_hit now (one-step lookahead, Eq. 7).

The paper samples candidate questions from a language model and translates
them to code.  This gym has no language model: candidate questions are drawn
from ``propose_question``, a fixed generator of the question kinds people and
LMs ask (rows, columns, tiles, blocks, halves/quadrants, ship orientation,
ship location, ship length, tile counts), written in the evaluator's question
language.  Q_Bayes is unchanged: it scores the k sampled candidates by EIG.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from eval import engine as E

ROWS = "ABCDEFGH"


def _tiles(rows, cols) -> List[str]:
    return [f"{ROWS[r]}{c + 1}" for r in rows for c in cols]


REGIONS = {
    "upper half": _tiles(range(0, 4), range(8)),
    "lower half": _tiles(range(4, 8), range(8)),
    "left half": _tiles(range(8), range(0, 4)),
    "right half": _tiles(range(8), range(4, 8)),
    "upper left quadrant": _tiles(range(0, 4), range(0, 4)),
    "upper right quadrant": _tiles(range(0, 4), range(4, 8)),
    "lower left quadrant": _tiles(range(4, 8), range(0, 4)),
    "lower right quadrant": _tiles(range(4, 8), range(4, 8)),
}

_KINDS = ("row", "column", "tile", "block", "region", "orientation", "ship_region", "length", "count")
_KIND_P = np.array([0.20, 0.20, 0.15, 0.13, 0.08, 0.08, 0.10, 0.03, 0.03])


def _line(rng: np.random.Generator) -> List[str]:
    if rng.random() < 0.5:
        r = int(rng.integers(8))
        return _tiles([r], range(8))
    c = int(rng.integers(8))
    return _tiles(range(8), [c])


def propose_question(rng: np.random.Generator, obs: Dict[str, Any]) -> Dict[str, Any]:
    """One candidate question, the stand-in for a single LM question sample."""
    partial = E.as_flat_board(obs["board"])
    kind = _KINDS[int(rng.choice(len(_KINDS), p=_KIND_P))]
    hidden_only = bool(rng.random() < 0.5)
    if kind == "row":
        r = int(rng.integers(8))
        return {"op": "any", "tiles": _tiles([r], range(8)), "hidden_only": hidden_only}
    if kind == "column":
        c = int(rng.integers(8))
        return {"op": "any", "tiles": _tiles(range(8), [c]), "hidden_only": hidden_only}
    if kind == "tile":
        hidden = np.flatnonzero(partial == E.HIDDEN)
        t = int(rng.choice(hidden)) if len(hidden) else int(rng.integers(64))
        return {"op": "any", "tiles": [E.TILE_NAMES[t]]}
    if kind == "block":
        h, w = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        r0, c0 = int(rng.integers(0, 9 - h)), int(rng.integers(0, 9 - w))
        return {"op": "any", "tiles": _tiles(range(r0, r0 + h), range(c0, c0 + w)), "hidden_only": hidden_only}
    if kind == "region":
        name = list(REGIONS)[int(rng.integers(len(REGIONS)))]
        return {"op": "any", "tiles": REGIONS[name], "hidden_only": hidden_only}
    ship = E.SHIP_LABELS[int(rng.integers(4))]
    if kind == "orientation":
        return {"op": "horizontal", "ship": ship}
    if kind == "ship_region":
        if rng.random() < 0.5:
            tiles = REGIONS[list(REGIONS)[int(rng.integers(len(REGIONS)))]]
        else:
            tiles = _line(rng)
        return {"op": "any", "tiles": tiles, "ship": ship}
    if kind == "length":
        return {"op": "length", "ship": ship, "cmp": ">=", "k": int(rng.integers(3, 6))}
    return {"op": "count", "tiles": _line(rng), "hidden_only": hidden_only, "cmp": ">=",
            "k": int(rng.integers(2, 4))}


class Belief:
    """Weighted particle approximation of the Captain's belief for one turn."""

    def __init__(self, rng: np.random.Generator, obs: Dict[str, Any], n_samples: int, epsilon: float):
        self.epsilon = float(epsilon)
        self.partial = E.as_flat_board(obs["board"])
        self.hidden = self.partial == E.HIDDEN
        self.tracker = E.normalise_tracker(obs.get("ship_tracker"))
        self.boards = E.sample_boards(rng, n_samples, self.partial, self.tracker)
        history = []
        for h in obs.get("history", []):
            try:
                compiled = E.compile_question(h["question"])
            except E.QuestionError:
                continue
            history.append((compiled, bool(h["answer"]), E.as_flat_board(h["board"])))
        if len(self.boards):
            self.w = E.normalise_log_weights(E.history_log_weights(self.boards, history, self.epsilon))
        else:
            self.w = np.zeros(0)
        self.ship = (self.boards > 0).astype(np.float64)

    @property
    def empty(self) -> bool:
        return len(self.boards) == 0

    def map_move(self, w: Optional[np.ndarray] = None) -> Tuple[int, float]:
        w = self.w if w is None else w
        total = float(w.sum())
        p = w @ self.ship
        if total > 0:
            p = p / total
        p = np.where(self.hidden, p, -np.inf)
        idx = int(np.argmax(p))
        return idx, float(p[idx])

    def answers(self, compiled) -> np.ndarray:
        return E.evaluate_question(compiled, self.boards, self.partial)

    def p_yes(self, ans: np.ndarray) -> float:
        return float(self.w[ans].sum())

    def eig(self, ans: np.ndarray) -> float:
        if ans.all() or not ans.any():
            return 0.0
        return E.eig_from_p(self.p_yes(ans), self.epsilon)

    def expected_post_question_hit_prob(self, ans: np.ndarray) -> float:
        """sum_a Pr(A~ = a) max_u p_hit(u | a)   (paper Eq. 7, official planner)."""
        eps = self.epsilon
        p_obs_yes = eps + (1.0 - 2.0 * eps) * self.p_yes(ans)
        out = 0.0
        for observed, prob in ((True, p_obs_yes), (False, 1.0 - p_obs_yes)):
            like = np.where(ans == observed, 1.0 - eps, eps)
            _, map_prob = self.map_move(self.w * like)
            out += prob * map_prob
        return out


def propose_partition(rng: np.random.Generator, belief: Belief, target: float = 0.5) -> Dict[str, Any]:
    """A tile-set question built to split the current belief near 50/50 (a
    stronger question generator, used only by non-reference variants)."""
    hidden_idx = np.flatnonzero(belief.hidden)
    order = rng.permutation(hidden_idx)
    covered = np.zeros(len(belief.boards), dtype=bool)
    chosen: List[int] = []
    ship = belief.ship > 0
    for t in order:
        new_cov = covered | ship[:, t]
        p_new = float(belief.w[new_cov].sum())
        if p_new >= target:
            p_old = float(belief.w[covered].sum())
            if not chosen or abs(p_new - target) < abs(p_old - target):
                chosen.append(int(t))
            break
        covered = new_cov
        chosen.append(int(t))
    if not chosen:
        chosen = [int(hidden_idx[0])] if len(hidden_idx) else [0]
    return {"op": "any", "tiles": [E.TILE_NAMES[t] for t in chosen], "hidden_only": True}


class BayesCaptain:
    """Bayes-M / Bayes-QM / Bayes-QMD Captain (paper Table 1 without the LM).

    decision = "lookahead" -> D_Bayes (Bayes-QMD)
    decision = "prob"      -> ask with probability q_prob each turn (stand-in for
                              the LM's ask/shoot decision; official repo's
                              ProbabilisticDecisionStrategy, default 0.7)
    decision = "never"     -> never ask (MAP shooting only)
    k = number of candidate questions per question turn (k = 1: no EIG selection).
    """

    def __init__(self, decision: str = "lookahead", k: int = 10, n_samples: int = 1000,
                 epsilon: float = 0.1, gamma: float = 0.95, q_prob: float = 0.7,
                 proposal: str = "random"):
        self.decision = decision
        self.k = max(1, int(k))
        self.n_samples = int(n_samples)
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.q_prob = float(q_prob)
        self.proposal = proposal
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))

    # -- helpers ---------------------------------------------------------
    def _fallback_move(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        partial = E.as_flat_board(obs["board"])
        hidden = partial == E.HIDDEN
        sunk_codes = {E.LABEL_TO_CODE[lab] for _, lab in (E.normalise_tracker(obs.get("ship_tracker")) or []) if lab}
        cand = []
        for t in np.flatnonzero((partial > 0) & ~np.isin(partial, list(sunk_codes) or [-9])):
            r, c = divmod(int(t), 8)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < 8 and 0 <= cc < 8 and hidden[rr * 8 + cc]:
                    cand.append(rr * 8 + cc)
        pool = cand if cand else list(np.flatnonzero(hidden))
        return {"action": "move", "tile": E.TILE_NAMES[int(self.rng.choice(pool))]}

    def _candidates(self, belief: Belief, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for i in range(self.k):
            if self.proposal == "partition" or (self.proposal == "mixed" and i % 2 == 1):
                out.append(propose_partition(self.rng, belief))
            else:
                out.append(propose_question(self.rng, obs))
        return out

    def best_question(self, belief: Belief, obs: Dict[str, Any]):
        best = None
        for q in self._candidates(belief, obs):
            try:
                compiled = E.compile_question(q)
            except E.QuestionError:
                continue
            ans = belief.answers(compiled)
            eig = belief.eig(ans)
            if best is None or eig > best[1]:
                best = (q, eig, ans)
        return best

    # -- policy ----------------------------------------------------------
    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        q_left = int(obs.get("questions_remaining", 0))
        want_question = False
        if self.decision == "prob" and q_left > 0:
            want_question = bool(self.rng.random() < self.q_prob)
        belief = Belief(self.rng, obs, self.n_samples, self.epsilon)
        if belief.empty:
            return self._fallback_move(obs)
        move, p_before = belief.map_move()
        if q_left > 0 and self.decision != "never":
            if self.decision == "prob":
                if want_question:
                    best = self.best_question(belief, obs)
                    if best is not None:
                        return {"action": "question", "question": best[0]}
            elif self.decision == "lookahead":
                best = self.best_question(belief, obs)
                if best is not None:
                    p_after = belief.expected_post_question_hit_prob(best[2])
                    if self.gamma * p_after > p_before:
                        return {"action": "question", "question": best[0]}
        return {"action": "move", "tile": E.TILE_NAMES[move]}


PRESETS = {
    # the paper's full method: Q_Bayes + M_Bayes + D_Bayes
    "bayes_qmd": dict(decision="lookahead", k=10, n_samples=1000, epsilon=0.1, gamma=0.95),
    # Q_Bayes + M_Bayes, LM decision replaced by the probabilistic stand-in
    "bayes_qm": dict(decision="prob", k=10, n_samples=1000, epsilon=0.1, q_prob=0.7),
    # M_Bayes only: one sampled (LM-like) question per question turn, no EIG selection
    "bayes_m": dict(decision="prob", k=1, n_samples=1000, epsilon=0.1, q_prob=0.7),
}
