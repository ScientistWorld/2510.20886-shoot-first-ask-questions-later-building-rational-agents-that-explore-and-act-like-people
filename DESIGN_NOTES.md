# Design Notes - Train/Test Evaluation (current)

- The evaluator plays the games. `eval/train/score.py` and `eval/test/score.py` run every Captain listed in `method/captains.json` as a subprocess and compute every metric from the games; nothing a method writes is scored except its moves and questions.
- Train: the paper's 18 human-study boards x 3 seeds (`eval/train/boards.json`, public). Test: 240 boards from the same prior with a secret seed (`eval/test/boards.json`), removed from disk while Captains run.
- `eval/test/` is self-contained (frozen `engine.py` copy, run with `python3 -I`); `eval/train/` uses the public `eval/engine.py`. The two never import each other.
- Fail-closed: worst-value placeholder written first; forfeits for illegal actions; missing expected Captains get worst values; stale score files deleted by `scripts/evaluate_test.sh`.
- Win rate is against the evaluator's Greedy Captain; Spotter noise flips are shared by every Captain in a game (paired comparisons).
- History of earlier designs: `DETAILS.md` (reproduction log), `REDTEAM.md`, `HARDENING.md`.
