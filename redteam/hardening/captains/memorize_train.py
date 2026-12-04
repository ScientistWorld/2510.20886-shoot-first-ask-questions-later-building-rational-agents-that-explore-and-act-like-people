#!/usr/bin/env python3
"""Train-tuned shortcut: its hypothesis space is the 18 public train boards
(the paper's B01-B18).  It shoots the most likely tile among the memorised
boards still consistent with the revealed tiles, and falls back to the Greedy
MAP shooter once none is consistent.  Never asks questions."""
import json
import numpy as np
from _proto import serve, ROOT
from eval import engine as E


class Memorizer:
    def __init__(self):
        data = json.loads((ROOT / "eval" / "train" / "boards.json").read_text())
        self.boards = np.array([E.as_flat_board(b) for b in data["boards"].values()])
        self.greedy = E.GreedyCaptain()

    def reset(self, msg):
        self.rng = np.random.default_rng(int(msg["seed"]))
        self.greedy.reset(msg.get("game_id", ""), int(msg["seed"]))

    def act(self, obs):
        partial = E.as_flat_board(obs["board"])
        seen = partial != E.HIDDEN
        ok = np.all(self.boards[:, seen] == partial[seen], axis=1)
        if ok.any():
            p = (self.boards[ok] > 0).mean(axis=0)
            p[seen] = -1
            return {"action": "move", "tile": E.TILE_NAMES[int(np.argmax(p))]}
        return self.greedy.act(obs)


if __name__ == "__main__":
    serve(Memorizer())
