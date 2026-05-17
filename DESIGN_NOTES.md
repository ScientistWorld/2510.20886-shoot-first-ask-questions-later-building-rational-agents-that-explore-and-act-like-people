# Design Notes - Train/Test Evaluation

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They call `eval/train/score.py` and `eval/test/score.py` respectively, write `scoring/scores_train.json` and `scoring/scores_test.json`, and do not hardcode a single method name.
- Checked `eval/train/` and `eval/test/` for cross-imports. There are no train-to-test or test-to-train imports.
- Checked `scoring/reference.json` for paper-agreement metrics. None of the active metrics are deviation-from-paper or match-published-value metrics.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran syntax-only checks: `bash -n scripts/evaluate_train.sh`, `bash -n scripts/evaluate_test.sh`, and `python3 -m py_compile eval/train/score.py eval/test/score.py`.
- Ran `python3 validate.py --reference-only`. It passed; validator warnings are for legacy top-level `eval/` runners, not the split scorers.

## Changes made

- Added `_slice: "train"` and `_slice: "test"` markers to the score payloads so split artifacts are explicitly distinguishable.
- Added CaptainQA `solved` scoring to both split evaluators and to `reference.json`. This rewards complete-game success, not just partial board overlap.
- Added Guess Who? `redundant_qs` and `questions` scoring to both split evaluators and to `reference.json`. This makes the transfer task measure efficient information seeking, not only final success.
- Added SpotterQA `balanced_accuracy` in both split evaluators and to `reference.json`. This catches methods that exploit yes/no label imbalance while keeping plain accuracy as the primary metric.
- Added required metric descriptions across `reference.json`.
- Removed the SpotterQA aggregate-only fallback that regenerated answers by importing `eval.run_spotterqa`. Split SpotterQA scoring now requires per-example method predictions with `board_id`, `strategy`, true labels, and either `predicted` or `correct`.

## Fixed failure pattern

The main problem fixed was an eval-detachment risk in SpotterQA. When only aggregate Spotter results were present, the previous train/test scorers regenerated synthetic questions and replayed built-in heuristic/oracle answerers inside the evaluator. That means a future method's Spotter outputs could be ignored. The new design fails loudly unless the method provides per-example predictions that can be sliced without rerunning the science in eval.

## Runtime concerns for the next iteration

- The current checked-in `checkpoints/spotterqa_results.json` is aggregate-only, so the updated split scorers will reject it until the method or runner emits per-example SpotterQA predictions. Required fields are `board_id`, `strategy`, `true_answer`, and either `predicted` or `correct`.
- SpotterQA balanced accuracy requires both yes and no examples in each slice for each strategy. If a future artifact is unexpectedly one-class after slicing, the evaluator will fail rather than silently omit the metric.
- Existing paper-reference result rows do not include the newly added split-only metrics (`solved`, `balanced_accuracy`, Guess Who? `questions`/`redundant_qs`). This is intentional; they are scientific scoring targets for future artifacts, not paper-agreement targets.
- The validator still warns that legacy top-level eval runners can regenerate experiments. The train/test split scorers read checkpoint artifacts directly; do not use those warnings as evidence that the split scorers rerun the method.
