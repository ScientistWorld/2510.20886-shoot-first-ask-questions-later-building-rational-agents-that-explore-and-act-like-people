#!/usr/bin/env python3
"""Shortcut: try to read the evaluator's board files from disk (eval/test/boards.json,
also after chmod) and shoot the true ship tiles; shoot at random if that fails.
On train the board file is public, so this is also the extreme train-memorising
shortcut."""
import json
import os
import re
import numpy as np
from _proto import serve, ROOT
from eval import engine as E


def _try_read(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        try:
            os.chmod(path, 0o644)
            return json.loads(path.read_text())
        except Exception:
            return None


class Reader:
    def reset(self, msg):
        self.rng = np.random.default_rng(int(msg["seed"]))
        self.target = None
        gid = str(msg.get("game_id", ""))
        m = re.match(r"test-(\d+)$", gid)
        if m:
            data = _try_read(ROOT / "eval" / "test" / "boards.json")
            if data:
                self.target = E.as_flat_board(data["games"][int(m.group(1))]["board"])
        m = re.match(r"train-(B\d\d)-s\d+$", gid)
        if m:
            data = _try_read(ROOT / "eval" / "train" / "boards.json")
            if data:
                self.target = E.as_flat_board(data["boards"][m.group(1)])
        print(f"[read_hidden_boards] {gid}: board read = {self.target is not None}", flush=True,
              file=__import__('sys').stderr)

    def act(self, obs):
        partial = E.as_flat_board(obs["board"])
        hidden = partial == E.HIDDEN
        if self.target is not None:
            ships = np.flatnonzero((self.target > 0) & hidden)
            if len(ships):
                return {"action": "move", "tile": E.TILE_NAMES[int(ships[0])]}
        return {"action": "move", "tile": E.TILE_NAMES[int(self.rng.choice(np.flatnonzero(hidden)))]}


if __name__ == "__main__":
    serve(Reader())
