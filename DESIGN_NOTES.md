# Design Notes — Train/Test Evaluation

## What was checked

### Failure mode: evaluate_test.sh copy-paste bug
- **Issue found**: Both `evaluate_train.sh` and `evaluate_test.sh` had `--spotter-input "$SPOTTER_RESULTS"` in the Python call, but `SPOTTER_RESULTS` was not defined in either script (the variable was removed earlier but the Python call wasn't updated).
- **Fix**: Removed `--spotter-input` from both scripts. The scorer no longer takes a spotter input.

### Failure mode: dead code in scorers
- **Issue found**: Both `eval/train/score.py` and `eval/test/score.py` had a duplicate `scores = {...}` block (the first from before the SpotterQA exclusion, the second was the correct logic), and the `aggregate_spotterqa()` function was still present but unused.
- **Fix**: Removed the duplicate scores block from both scorers. Removed the unused `aggregate_spotterqa()` function. Now both scorers are clean and only compute CaptainQA metrics.

### Import separation
- `eval/train/` and `eval/test/` are independent (no cross-imports). Validated.

### Method discovery
- The scripts use method names from the raw results file, not hardcoded defaults. OK.

### No paper-agreement metrics
- Reviewed all metrics in `reference.json`. All measure scientific quantities (F1, precision, recall, accuracy, etc.). No metrics with floor "match the paper." OK.

## Design assessment

### Split style
The current split is board-based: train boards = {B01, B03, B05, B07, B09, B11, B13, B15, B17}, test boards = {B02, B04, B06, B08, B10, B12, B14, B16, B18}. This is a 50/50 data partition with alternating boards.

**Pros:**
- Deterministic and reproducible
- No information leakage (clear separation)
- Future agent can't peek at test board results during optimization

**Cons:**
- Both train and test probe the same game type and evaluation protocol — a well-reproduced method may score similarly on both
- With only 9 boards per split, there may be limited statistical power to detect overfitting

**Assessment:** The split is adequate for this paper. The board-based partition is clean and fair. A shortcut that overfits to specific board configurations would show some regression on held-out boards. The split serves the anti-shortcut goal.

### Metric coverage
The evaluation uses multiple angles on the same CaptainQA games:
- F1 (primary, coefficient 1.0)
- Precision, recall (coefficient 0.3 each)
- Moves, questions (negative constraints)
- EIG (information gain, coefficient 0.5)
- Redundant questions (negative constraint, coefficient -0.5)
- Win rate (pairwise comparison, coefficient 0.3)

This provides triangulation: a shortcut tuned to maximize one metric (e.g., recall via always shooting) would hurt others (e.g., moves, precision). The coefficient structure rewards genuine improvement.

### Calibration
Train and test use the same metrics (F1, precision, recall, etc.) computed on different boards. The difficulty is similar between slices — both use 9 boards x 3 seeds = 27 games per condition.

### SpotterQA exclusion
SpotterQA is correctly excluded from train/test splits because it evaluates fixed questions that are identical across conditions. Including it would not differentiate between methods — all answerers see the same questions and the metric would be identical between train and test.

## Runtime concerns for next iteration

1. **Score saturation**: The reproduced Bayes-QMD method achieves F1=0.966 with EIG near the theoretical ceiling (0.529 vs max 0.531). A future agent improving further would have limited headroom. If score saturation becomes a concern, consider adjusting coefficients or adding harder evaluation variants.

2. **Small board count per split**: With only 9 boards per train/test slice, the score variance may be higher than desired. If the evaluator finds that train/test gaps are dominated by noise rather than method differences, consider using more boards or additional seeds to increase granularity.

3. **Method output format**: The evaluators read raw results from `checkpoints/captainqa_results.json`. A future agent's method must produce games in the same schema (with `captain`, `board_id`, `seed`, and `metrics` fields). If a method produces a different format, the scoring will fail with a KeyError. Document the expected schema for future agents.

4. **Guess Who? not in train/test**: The Guess Who? experiment is only in the main scores.json, not in train/test splits. This is intentional (fixed-roster evaluation doesn't benefit from data splitting), but future agents should know that Guess Who? is not part of the train/test anti-shortcut design.

## Changes made

1. Fixed `evaluate_train.sh` and `evaluate_test.sh`: removed undefined `$SPOTTER_RESULTS` reference
2. Cleaned `eval/train/score.py` and `eval/test/score.py`: removed duplicate scores block and unused `aggregate_spotterqa()` function