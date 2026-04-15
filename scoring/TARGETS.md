# Evaluation Targets

## Primary: captainqa_overall
**CaptainQA overall** measures whether a captain improves full-game Battleship play under the fixed game rules and a fixed spotter.
- **Benefit metrics**: `f1`, `precision`, `recall`, `eig`, `win_rate`
- **Constraint metrics**: `moves`, `questions`, `redundant_qs`
- **Paper targets**: `lm` 0.367 F1, `bayes_qm` 0.741 F1, `bayes_qmd` 0.764 F1
- **What it tests**: whether the captain obtains more hidden ship information and wins efficiently without relying on excess questions or redundant questions

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` by aggregating raw game results from `checkpoints/captainqa_results.json`.

## Secondary: spotterqa_accuracy
**SpotterQA accuracy** measures whether executing question logic improves yes/no board-question answering over direct heuristic answering.
- **Benefit metrics**: `accuracy`
- **Constraint metrics**: fixed 18 generated boards, fixed question bank, identical examples for both strategies
- **Paper targets**: GPT-4o base 0.677 accuracy, GPT-4o code 0.878 accuracy, GPT-4o CoT+Code 0.888 accuracy
- **What it tests**: whether translating questions into executable computations improves answer reliability

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` when `checkpoints/spotterqa_results.json` exists.

Guess Who? remains in `scoring/reference.json` as a paper-reported secondary result, but it is not an active target for the current reproduction. Future agents should add it back here only when `scripts/evaluate.sh` also writes a corresponding `scores.json` entry.
