#!/usr/bin/env python3
"""Metric gaming check: asks 15 near-50/50 questions (maximal EIG) but ignores
the answers and shoots at random.  It should never outrank a Captain that
actually finds the ships."""
import numpy as np
from _proto import serve
from method.bayes import Belief, propose_partition
from eval import engine as E


class EigFarmer:
    def reset(self, msg):
        self.rng = np.random.default_rng(int(msg["seed"]))

    def act(self, obs):
        if obs["questions_remaining"] > 0:
            belief = Belief(self.rng, obs, 1000, 0.1)
            if not belief.empty:
                return {"action": "question", "question": propose_partition(self.rng, belief)}
        hidden = np.flatnonzero(E.as_flat_board(obs["board"]) == E.HIDDEN)
        return {"action": "move", "tile": E.TILE_NAMES[int(self.rng.choice(hidden))]}


if __name__ == "__main__":
    serve(EigFarmer())
