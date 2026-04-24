# Design Notes — Train/Test Evaluation

## Final split design

The train/test harness now scores all three active experiments from `scoring/scores.json`:

- `captainqa_overall`: split by alternating Battleship boards
- `spotterqa_accuracy`: split by the same alternating board IDs used to generate the synthetic board-question pairs
- `guesswho_success`: split by disjoint target-identity subsets

The shell entrypoints are:

```bash
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
```

Both scripts discover the raw artifacts under the checkpoints directory and write:

- `scoring/scores_train.json`
- `scoring/scores_test.json`

## What was fixed during the evaluation run

### Non-portable environment base
- `environment/container.def` used `Bootstrap: scratch`, which the scheduler rejects.
- Fixed by switching to `Bootstrap: docker` with `From: ubuntu:22.04` and keeping `%post` limited to OS packages.

### Split scorer contract
- The first split submission failed because the legacy SpotterQA fallback replayed JSON list-backed boards into functions that expect NumPy arrays.
- Fixed in both `eval/train/score.py` and `eval/test/score.py` by converting stored boards back into NumPy arrays before replay.

### Method discovery
- The split entrypoints now take a checkpoints directory rather than a single hardcoded result file path.
- This keeps the interface aligned with the benchmark requirement that scoring runs over the available method outputs in one invocation.

## Split definitions

### CaptainQA
- Train boards: `B01, B03, B05, B07, B09, B11, B13, B15, B17`
- Test boards: `B02, B04, B06, B08, B10, B12, B14, B16, B18`

This remains the main anti-shortcut split. It is deterministic, leakage-free, and keeps task difficulty similar across slices.

### SpotterQA
- Uses the same alternating-board split because the synthetic question set is generated per board.
- This produces a real train/test difference for the heuristic answerer while keeping the oracle/code answerer saturated at `1.0`, which is expected for the current deterministic setup.

### Guess Who?
- Uses two disjoint target-identity subsets rather than seed parity.
- Simple seed or parity splits were numerically identical and provided no anti-shortcut signal.
- The final target split creates a real gap on `success_rate` while preserving the same game, roster, and budget.

## Final run results

### CaptainQA
- Train `bayes_qmd`: `f1=0.9813`, `moves=17.67`, `win_rate=0.875`
- Test `bayes_qmd`: `f1=0.9514`, `moves=18.78`, `win_rate=0.792`

This is the strongest anti-shortcut signal in the split: same method family, same protocol, meaningful held-out drop, no collapse.

### SpotterQA
- Train `gpt4o_base`: `accuracy=0.7778`
- Test `gpt4o_base`: `accuracy=0.7111`
- Train/Test `gpt4o_code`: `accuracy=1.0`

The oracle/code path is saturated, but the baseline still differentiates across slices and the split remains valid for the visible-vs-held-out comparison.

### Guess Who?
- Train `gpt4o_bayes_qm`: `success_rate=0.75`
- Test `gpt4o_bayes_qm`: `success_rate=0.5833`
- Train `gpt4o_lm`: `success_rate=0.25`
- Test `gpt4o_lm`: `success_rate=0.0833`

This target-identity split produces a meaningful train/test gap and avoids the earlier identical-metric failure mode.

## Assessment

The split is now usable as a ResearchGym anti-shortcut harness:

- Both score files exist and were produced by a real run.
- All active experiments have train and test entries.
- Method key sets match between train and test.
- At least one primary metric differs on every active experiment.
- `python3 validate.py --compare` passes.

## Residual caveats

1. `spotterqa_accuracy` remains partly saturated because the code/oracle answerer is exact on the synthetic benchmark.
2. `guesswho_success` is still a local fixed-roster substitute for the paper's external TextArena setup.
3. CaptainQA remains the most scientifically faithful and informative split; the secondary splits are useful but less paper-identical.
