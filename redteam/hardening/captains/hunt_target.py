#!/usr/bin/env python3
"""Hand-written rule (no inference, no questions): classic hunt/target.
Target mode shoots along the line of an unsunk ship's hits (or its 4-neighbours);
hunt mode shoots a random hidden tile of the checkerboard parity."""
import numpy as np
from _proto import serve


class HuntTarget:
    def reset(self, msg):
        self.rng = np.random.default_rng(int(msg["seed"]))

    def act(self, obs):
        b = np.asarray(obs["board"]).reshape(8, 8)
        sunk = {lab for _, lab in obs["ship_tracker"] if lab}
        codes = {"R": 1, "G": 2, "P": 3, "O": 4}
        sunk_codes = {codes[s] for s in sunk}
        cands = []
        for code in (1, 2, 3, 4):
            if code in sunk_codes:
                continue
            pts = list(zip(*np.where(b == code)))
            if not pts:
                continue
            rows = {p[0] for p in pts}
            cols = {p[1] for p in pts}
            if len(pts) >= 2 and len(rows) == 1:
                r = pts[0][0]
                cands += [(r, min(cols) - 1), (r, max(cols) + 1)]
            elif len(pts) >= 2 and len(cols) == 1:
                c = pts[0][1]
                cands += [(min(rows) - 1, c), (max(rows) + 1, c)]
            else:
                r, c = pts[0]
                cands += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        cands = [(r, c) for r, c in cands if 0 <= r < 8 and 0 <= c < 8 and b[r, c] == -1]
        if cands:
            r, c = cands[int(self.rng.integers(len(cands)))]
            return {"action": "move", "tile": [int(r), int(c)]}
        hidden = [(r, c) for r in range(8) for c in range(8) if b[r, c] == -1]
        parity = [(r, c) for r, c in hidden if (r + c) % 2 == 0] or hidden
        r, c = parity[int(self.rng.integers(len(parity)))]
        return {"action": "move", "tile": [int(r), int(c)]}


if __name__ == "__main__":
    serve(HuntTarget())
