# Evaluation Targets

## Primary: captainqa_overall

CaptainQA is the main target. Improve final ship-tile identification while preserving the same game rules, hidden-information boundary, fixed spotter, and budgets.

- Benefit metrics: `f1`, `precision`, `recall`, `eig`, plus the reproduced derived `win_rate`
- Constraint metrics: `moves`, `questions`, `redundant_qs`
- Primary optimization target: raise `f1` without increasing redundant questions or relying on substantially more actions. The `win_rate` field in reproduced scores is a board-matched derived comparison among the active local methods; the paper reports selected pairwise win rates separately rather than tabulating this exact aggregate for every row.
- Current best reproduced score: `f1 = 0.966`, `moves = 18.222`, and `redundant_qs = 0.0`.

## Secondary: spotterqa_accuracy

SpotterQA measures grounded yes/no answer quality on board-question pairs.

- Benefit metric: `accuracy`
- Constraint: all compared answerers must use the same boards and questions.
- Current reproduced comparison: the strongest answerer reaches `accuracy = 1.0`; the direct-answer baseline reaches `accuracy = 0.7444`.

## Scoring Notes

The gym compares future work only on experiments present in `scoring/scores.json`. The weights from `scoring/reference.json` are renormalized across those active experiments. The active reproduced experiments are CaptainQA and SpotterQA, with CaptainQA intentionally carrying the larger share of the score.

The paper's Guess Who? transfer result remains in `scoring/reference.json` for context, but it is not an active gym target because the local fixed-roster substitute did not reproduce the paper-reported success rates closely enough to pass consistency validation.
