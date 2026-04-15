# Evaluation Targets

## Primary: captainqa_overall
**CaptainQA overall** measures whether a captain improves full-game Battleship play under the fixed game rules and a fixed spotter.
- **Benefit metrics**: `f1`, `precision`, `recall`, `eig`, `win_rate`
- **Constraint metrics**: `moves`, `questions`, `redundant_qs`
- **Paper targets**: `lm` 0.367 F1, `bayes_qm` 0.741 F1, `bayes_qmd` 0.764 F1
- **What it tests**: whether the captain obtains more hidden ship information and wins efficiently without relying on excess questions or redundant questions

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` by aggregating raw game results from `checkpoints/captainqa_results.json`.

SpotterQA and Guess Who? remain in `scoring/reference.json` as paper-reported secondary results, but they are not active targets for the current reproduction because this workspace does not have a faithful local reproduction of those two benchmarks. Future agents should add them back here only when `scripts/evaluate.sh` also writes corresponding `scores.json` entries.
