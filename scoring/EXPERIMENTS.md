# Experiment Overview

One scored experiment. The task, inputs, outputs and metrics are defined here; no solution algorithm is prescribed.

## captainqa_overall (weight 1.0)

The task is full games of Collaborative Battleship played as the Captain:

- 8×8 boards with four ships (R, G, P, O) of length 2–5, drawn from a fixed prior,
- at most 15 yes/no questions and 40 shots per game,
- a Spotter whose answers are flipped with probability 0.1.

Each turn the Captain receives the partial board, the ship tracker (ship lengths, and colours of sunk ships), its question/answer history and its remaining budgets. It replies with a shot or a question in the JSON question language (`briefing/problem.md`).

The evaluator plays every Captain listed in `method/captains.json`:

- **train:** the paper's 18 human-study boards × 3 seeds (54 games),
- **hidden test:** 240 boards from the same prior.

The evaluator computes everything from the games:

- `f1` (primary), `precision`, `recall`, `moves`, `questions`,
- `eig`: the expected information gain of each question under the evaluator's own posterior at asking time,
- `redundant_qs`,
- `win_rate`: against the evaluator's Greedy shoot-only Captain on the same board.

Every Captain sees the same boards and the same Spotter noise, so differences between Captains are paired comparisons.

The experiment tests whether an agent can gather information with questions and turn it into efficient, accurate shooting. Whether asking (and when) beats shooting alone shows in `f1`, `moves` and `win_rate`. Question quality shows in `eig` and `redundant_qs`.
