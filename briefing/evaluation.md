# Evaluation

## Output Contract

Evaluation consumes raw result files written under `checkpoints/` and writes aggregate scores to `scoring/scores.json`. A future method may use any implementation as long as it produces the same raw-result schemas expected by the scorers.

The standard entry point is:

```bash
bash scripts/evaluate.sh
```

Optional train/test scorers use the same raw CaptainQA and SpotterQA outputs:

```bash
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
```

## CaptainQA Metrics

CaptainQA treats final board discovery as binary classification over tiles.

- `f1`: harmonic mean of ship-tile precision and recall. This is the primary metric.
- `precision`: fraction of selected target tiles that are true ship tiles.
- `recall`: fraction of true ship tiles selected by the captain.
- `moves`: average shots taken. Lower is better.
- `questions`: average questions asked. Lower is better when final performance is held fixed.
- `eig`: average information value of asked questions under the fixed evaluator. Higher means questions split the remaining possibilities more effectively.
- `redundant_qs`: fraction of questions whose answer does not reduce the remaining uncertainty under the evaluator. Lower is better.
- `win_rate`: pairwise board-matched win rate against the other evaluated captain conditions, using completion and F1 as tie breakers.

## SpotterQA Metric

`accuracy` is the fraction of yes/no board questions answered correctly. Each compared answerer receives the same boards and questions.

## Guess Who? Metrics

- `success_rate`: fraction of games in which the final guess matches the hidden person. This is the primary metric.
- `eig`: average information value of the asked yes/no questions under the fixed roster and answer model.

## Protocol

1. CaptainQA uses fixed 8 x 8 boards, fixed ship-placement rules, fixed game budgets, and a fixed spotter for all captain conditions.
2. SpotterQA evaluates all answerers on identical board-question pairs.
3. Guess Who? evaluates all agents on identical target identities, roster, and question budget.
4. The scorer aggregates means over the produced games or examples and writes only computed values to `scoring/scores.json`.
5. Comparisons against the paper's reported values are provided by `python3 validate.py --compare`; those reference values are not used to compute reproduced scores.
