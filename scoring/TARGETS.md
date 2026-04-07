# Evaluation Targets

## Primary: captainqa_overall
**CaptainQA overall** measures whether the paper's Bayesian captain strategies improve full-game Battleship play.
- **Benefit metrics**: `f1`, `precision`, `recall`, `eig`, `won`
- **Constraint metrics**: `moves`, `redundant_qs`
- **Paper targets**: `lm` 0.367 F1, `greedy` 0.614 F1, `bayes_qm` 0.741 F1, `bayes_qmd` 0.764 F1
- **What it tests**: the actual Bayes-Q, Bayes-M, and Bayes-D computation from the paper, not a template-question surrogate

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` by aggregating raw game results from `method/run_official_captain.py`.
