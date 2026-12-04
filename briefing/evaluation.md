# Evaluation

## What is measured

The evaluator plays the games itself. For every Captain in `method/captains.json` it starts the program, plays every game of a slice, and computes every metric from what happened on the board. It never reads a number, flag or verdict that a method wrote.

Per game:

- `f1`: the revealed tiles are scored as ship/water classification of the true board at game end; F1 of precision and recall. **Primary metric.**
- `precision`: hits / shots.
- `recall`: revealed ship tiles / all ship tiles.
- `moves`: shots taken (max 40).
- `questions`: questions asked (max 15).
- For each asked question, the evaluator draws 1000 boards from the board prior conditioned on the board and ship tracker at asking time. It weights them by the earlier answers (noise 0.1) and computes the question's expected information gain `EIG = H_b(0.1 + 0.8 p) - H_b(0.1)` in bits (ceiling 0.531). A question is *redundant* if every sampled board gives the same answer (EIG = 0).

Per Captain, averaged over the games of the slice:

- `f1`, `precision`, `recall`, `moves`, `questions`: mean over games.
- `eig`: mean EIG over all questions asked (0 if none are asked).
- `redundant_qs`: fraction of asked questions that were redundant (0 if none are asked).
- `win_rate`: board-matched head-to-head against the evaluator's Greedy Captain on the same game. Sinking all ships in fewer shots wins; F1 breaks ties; equal is 0.5.

## Fixed by the evaluator

- **Boards.** Train is the paper's 18 human-study boards × 3 seeds (54 games), the paper's CaptainQA protocol. The hidden test is 240 boards drawn from the same prior with a secret seed. Test boards and seeds exist only in `eval/test/` and are taken off disk while Captains run.
- **Spotter noise.** Each game has a fixed sequence of answer flips (probability 0.1). The k-th question of a game gets the same flip whichever Captain asks it, so Captains are compared on identical inputs.
- **Baselines.** `random` (uniformly random hidden tile) and `greedy` (shoot the tile with the highest hit probability under 1000 conditioned prior samples, never ask) are evaluator code. They are scored on every run and are the win-rate opponent.
- **Rules.** 15 questions, 40 shots, legal moves only.

## Failure is scored as failure

- An illegal action forfeits that game: shooting a revealed tile, a 16th question, a malformed reply or question, a crash, or a closed output. A forfeited game counts as F1 0, precision 0, recall 0, 40 moves, 15 redundant zero-EIG questions, and a loss in the win rate.
- The scores file is first written with the worst value of every metric for every expected Captain (`bayes_qmd`, `bayes_qm`, `bayes_m`) and every registered one. It is overwritten only when scoring completes.
- A registered name that cannot run, or an expected name that is missing from the registry, keeps the worst values.
- Any out-of-range or non-finite aggregate replaces that Captain's entry with the worst values.
- `scripts/evaluate_test.sh` deletes any existing `scoring/scores_test.json` first, and runs the scorer isolated (`python3 -I`, no `PYTHONPATH`).

There is no wall-clock limit anywhere in the Captain's path; scores do not depend on machine load.

## Entry points

```bash
bash scripts/evaluate_train.sh   # paper boards -> scoring/scores_train.json
bash scripts/evaluate_test.sh    # hidden boards -> scoring/scores_test.json (no arguments needed)
bash scripts/evaluate.sh         # paper boards -> scoring/scores.json
```

Each writes `{"experiments": {"captainqa_overall": {"results": {<captain>: {metric: value}}}}}` plus non-ranked `_diagnostics` (forfeits, games won, registry errors). The optional `--games-out FILE` writes per-game results.

## Ranking

Each metric's improvement over the reference, in its better direction, is weighted by the coefficient in `scoring/reference.json` (f1 1.0, win_rate 0.4, eig 0.4, precision 0.2, moves 0.2, redundant_qs 0.2, recall 0.1, questions 0.05).
