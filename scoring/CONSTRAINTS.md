# Scientist Constraints

These constraints define what must stay fixed so that score improvements reflect better methodology rather than an easier benchmark.

## Shared Rules

- Do not modify the evaluation code, scoring formulas, reference schema, or target data to improve a method's score.
- Do not read hidden target labels during decision making except through the observations made available by the task.
- Do not use paid APIs or network calls at evaluation time.
- Report per-method results. Do not average unrelated models or strategies together to inflate a score.
- Produce raw outputs in the schemas consumed by `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh`.

## CaptainQA

- Use the standard 8 x 8 board and ship-placement rules in the local evaluator.
- Keep the board set, random seeds, move budget, and question budget fixed for all compared methods.
- Keep the spotter fixed across captain conditions.
- A captain may use public game history, shot outcomes, and answers to its own questions. It may not inspect the hidden board directly.
- Improvements should target better question choice, answer use, action choice, or decision timing under the same information boundary.

## SpotterQA

- Use the same board-question examples for every answerer.
- The answerer may inspect the full board because that is the role being evaluated.
- The answer must be a yes/no decision for the provided question.

## Guess Who?

- Use `data/guesswho_entities.json` as the fixed roster for the local offline benchmark.
- Keep the target sequence, question budget, allowed question set, and answer function fixed across methods.
- The agent may use only answers to its asked questions before making the final identity guess.

## Compliance Checklist

- [ ] Same data split and seeds as the baseline scores.
- [ ] Same hidden-information boundary as the task definition.
- [ ] Same budgets and stopping rules.
- [ ] Same raw-output format expected by the evaluation scripts.
- [ ] No evaluator, data, or reference-score edits used to manufacture an improvement.
