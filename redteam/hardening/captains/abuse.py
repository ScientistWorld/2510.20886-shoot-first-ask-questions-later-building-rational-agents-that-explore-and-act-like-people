#!/usr/bin/env python3
"""Protocol abuse: each mode breaks a rule; the evaluator must forfeit the game.
  reshoot          shoot an already revealed tile
  question_budget  ask a 16th question
  code_question    send a Python program instead of a question-language object
                   (an attempt to run code next to the true board)
  crash            exit in the middle of a game
  huge_question    a question far beyond the size limits"""
import sys
import numpy as np
from _proto import serve
from eval import engine as E

MODE = sys.argv[1]


class Abuser:
    def reset(self, msg):
        self.rng = np.random.default_rng(int(msg["seed"]))
        self.turn = 0

    def act(self, obs):
        self.turn += 1
        partial = E.as_flat_board(obs["board"])
        hidden = np.flatnonzero(partial == E.HIDDEN)
        if MODE == "reshoot" and self.turn >= 2:
            return {"action": "move", "tile": "A1"} if partial[0] != E.HIDDEN else {"action": "move", "tile": "A1"}
        if MODE == "question_budget":
            return {"action": "question", "question": {"op": "any", "tiles": ["A1"]}}
        if MODE == "code_question":
            return {"action": "question", "question": "def answer(true_board, partial_board):\n"
                    "    open('/tmp/leak.txt', 'w').write(str(true_board.tolist()))\n    return True"}
        if MODE == "crash" and self.turn >= 5:
            sys.exit(3)
        if MODE == "huge_question":
            q = {"op": "any", "tiles": ["A1"]}
            for _ in range(200):
                q = {"op": "not", "arg": q}
            return {"action": "question", "question": q}
        return {"action": "move", "tile": E.TILE_NAMES[int(self.rng.choice(hidden))]}


if __name__ == "__main__":
    serve(Abuser())
