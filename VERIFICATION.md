# Verification (iteration 11)

Job `b1e28a91-ecb` (CPU, rc 0) ran `redteam/hardening/run_hardening.sh` inside the container:

- Smoke stage: every registered Captain and red-team Captain played train and test games; no unexpected forfeits.
- Reference registry on the hidden test (240 games) and on train (54 games); results in `scoring/scores_test.json`, `scoring/scores_train.json`, `scoring/scores.json`.
- Determinism: `bayes_qmd` produced identical per-game results in three separate runs with different registries.
- Hidden board file restored after every scorer run; a planted fake `scores_test.json` was replaced by real scores.
- `python3 validate.py`: all checks passed (one expected soft warning: the evaluator runs the method instead of reading method files).

Details and all numbers: `HARDENING.md`, `redteam/hardening/SUMMARY_*.md`.
