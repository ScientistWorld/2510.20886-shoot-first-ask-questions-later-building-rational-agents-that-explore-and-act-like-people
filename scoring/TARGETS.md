# Evaluation Targets

## Primary: captainqa_overall

CaptainQA is the main target. Improve final ship-tile identification while preserving the same game rules, hidden-information boundary, fixed spotter, and budgets.

- Benefit metrics: `f1`, `precision`, `recall`, `eig`, plus the reproduced derived `win_rate`
- Constraint metrics: `moves`, `questions`, `redundant_qs`
- Primary optimization target: raise `f1` without increasing redundant questions or relying on substantially more actions. The `win_rate` field in reproduced scores is a board-matched derived comparison among the active local methods; the paper reports selected pairwise win rates separately rather than tabulating this exact aggregate for every row.
- Current best reproduced score: `bayes_qmd` with `f1 = 0.966`, `moves = 18.222`, and `redundant_qs = 0.0`.

## Secondary: spotterqa_accuracy

SpotterQA measures grounded yes/no answer quality on board-question pairs.

- Benefit metric: `accuracy`
- Constraint: all compared answerers must use the same boards and questions.
- Current reproduced comparison: `gpt4o_code` reaches `accuracy = 1.0`; `gpt4o_base` reaches `accuracy = 0.7444`.

## Secondary: guesswho_success

Guess Who? measures whether an agent can transfer yes/no information seeking to a fixed roster of people.

- Benefit metrics: `success_rate`, `eig`
- Constraint: fixed roster, hidden targets, answer function, and question budget.
- Current best reproduced score: `gpt4o_bayes_qm` and `llama4scout_bayes_qm` each reach `success_rate = 0.667`.

## Scoring Notes

The gym compares future work only on experiments present in `scoring/scores.json`. The weights from `scoring/reference.json` are renormalized across those active experiments. All three reproduced experiments are active, so the intended relative emphasis is CaptainQA first, SpotterQA second, and Guess Who? third.
