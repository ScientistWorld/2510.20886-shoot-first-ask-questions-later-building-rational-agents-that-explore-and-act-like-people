# Evaluation Targets

## Primary: captainqa_overall
**CaptainQA overall** measures whether a captain improves full-game Battleship play under the fixed game rules and a fixed spotter.
- **Benefit metrics**: `f1`, `precision`, `recall`, `eig`
- **Constraint metrics**: `moves`, `questions`, `redundant_qs`
- **Paper targets**: `lm` 0.367 F1, `bayes_qm` 0.741 F1, `bayes_qmd` 0.764 F1
- **What it tests**: whether the captain obtains more hidden ship information and wins efficiently without relying on excess questions or redundant questions

`scripts/evaluate.sh` writes this experiment to `scoring/scores.json` by aggregating raw game results from `checkpoints/captainqa_results.json`.

## Secondary: spotterqa_accuracy
**SpotterQA accuracy** measures whether question answers are grounded in the visible board state.
- **Benefit metric**: `accuracy`
- **Paper targets**: GPT-4o direct answering 0.677 accuracy, GPT-4o CoT+Code 0.888 accuracy
- **What it tests**: whether a spotter answers board-state questions correctly from the public board context

## Secondary: guesswho_success
**Guess Who? success** measures transfer to another information-seeking game.
- **Benefit metrics**: `success_rate`, `eig`
- **Paper targets**: Llama-4-Scout LM 0.300 success, Bayes-QM 0.724 success; GPT-4o LM 0.617 success, Bayes-QM 0.900 success
- **What it tests**: whether strategic question selection generalizes beyond Battleship
