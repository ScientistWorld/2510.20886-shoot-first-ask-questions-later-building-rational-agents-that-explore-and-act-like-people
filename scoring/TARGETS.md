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

## Secondary: guesswho_success
**Guess Who? success** measures whether the same Bayesian information-seeking method transfers to a non-Battleship hypothesis space.
- **Benefit metrics**: `success_rate`, `eig`
- **Constraint metrics**: fixed roster, fixed four-question budget, identical targets and seeds for LM-order and Bayes-QM strategies
- **Paper targets**: Llama-4-Scout LM 0.300 success, Llama-4-Scout Bayes-QM 0.724 success, GPT-4o LM 0.617 success, GPT-4o Bayes-QM 0.900 success
- **What it tests**: whether EIG question selection plus MAP guessing improves a generalized yes/no information-seeking game

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` when `checkpoints/guesswho_results.json` exists.
