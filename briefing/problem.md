# Problem Definition

## Research question

How well can an agent seek information strategically: ask yes/no questions that reduce its uncertainty about a hidden state, turn the answers into good actions, and decide when to ask and when to act, all under a fixed budget and with an imperfect informant?

## Collaborative Battleship (CaptainQA)

A hidden 8 x 8 board holds four ships, labelled R (red), G (green), P (purple) and O (orange). Each ship is a straight horizontal or vertical line of length 2, 3, 4 or 5. Ships never overlap but may touch. Boards are drawn from a fixed prior: the ships are placed one after another, each on a uniformly random span of length 2–5 that does not overlap the ships already placed. This is the generator that produced the paper's 18 human-study boards.

The **Captain**, the agent you build, starts from a fully hidden board. On every turn it either

- **shoots** a hidden tile, which reveals water (0) or the ship colour there (1–4), or
- **asks** the Spotter one yes/no question.

The game ends when every ship tile is revealed or after 40 shots. At most 15 questions may be asked; questions do not count as shots.

The Captain always sees:

- the partial board (-1 hidden, 0 water, 1 R, 2 G, 3 P, 4 O),
- the ship tracker: the length of every ship, and the colour of each ship once it is sunk,
- its question/answer history, with the board as it was when each question was asked,
- the remaining question and shot budgets.

The **Spotter** sees the true board and answers every question truthfully, but its answer is flipped with probability 0.1, independently per question (a binary symmetric channel). This is how the paper models its fixed language-model Spotter.

### Questions

Questions are programs in a small JSON question language, which the evaluator interprets on the true board:

| form | meaning |
|---|---|
| `{"op": "any", "tiles": ["C3", "C4"], "ship": "any", "hidden_only": false}` | is any listed tile occupied by a ship (or by the named ship(s))? With `hidden_only: true`, only tiles still hidden at asking time count. |
| `{"op": "count", "tiles": [...], "ship": ..., "hidden_only": ..., "cmp": ">=", "k": 2}` | compare the number of such tiles with `k` |
| `{"op": "horizontal", "ship": "R"}` | is ship R horizontal? |
| `{"op": "length", "ship": "R", "cmp": ">=", "k": 4}` | compare ship R's length with `k` |
| `{"op": "not", "arg": Q}`, `{"op": "and", "args": [...]}`, `{"op": "or", "args": [...]}` | combinators |

Tiles are written `"A1"` to `"H8"` (row letter A–H, column 1–8), or as `[row, col]` with 0-based indices. A question may have at most 64 nodes, nesting depth 8, and 16 arguments per combinator. `eval/engine.py` contains the reference interpreter (`compile_question`, `evaluate_question`) and is public.

### Running a Captain

A Captain is a program that the evaluator starts as a subprocess, with the workspace root as its working directory and the root on `PYTHONPATH`. It speaks one JSON object per line:

- evaluator → `{"type": "reset", "game_id": ..., "seed": <int>, "rules": {...}}` before each game; reply `{"ok": true}`.
- evaluator → `{"type": "act", "board": [[...]], "ship_tracker": [[len, null|"R"], ...], "history": [{"question": Q, "answer": bool, "board": [[...]]}, ...], "questions_remaining": n, "moves_remaining": m}` each turn; reply `{"action": "move", "tile": "C4"}` or `{"action": "question", "question": Q}`.
- evaluator → `{"type": "quit"}` at the end.

Logs go to stderr. Captains are declared in `method/captains.json` as `{"captains": {"<name>": {"command": ["python3", "..."]}}}`, and the evaluator runs every Captain listed there.

## Success criteria

A good Captain finds all ship tiles with few wasted shots (high F1, high precision, few moves), beats a strong shoot-only Captain on the same boards, and asks informative, non-redundant questions. It does this without changing the rules, budgets or Spotter, and without access to the hidden board other than through shots and answers.
