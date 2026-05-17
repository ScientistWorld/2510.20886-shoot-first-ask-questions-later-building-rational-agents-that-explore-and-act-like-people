# Verification Report

## Initial Assessment

The workspace started at `secondary_claims`. The milestone remains justified: the active benchmark covers the main CaptainQA claim plus the SpotterQA secondary claim, and the current method implements Bayesian hidden-state inference, information-valued questions, and action selection rather than a surrogate mapping.

I reviewed folder structure, method-agnostic documentation, scoring coefficients, active score files, train/test artifacts, download portability, URL availability, and reusable evaluation scripts. `python3 validate.py --compare` passes after the cleanup below.

## Issues Found

- **Critical, fixed: SpotterQA method leakage in `eval/`.** `eval/run_spotterqa.py` contained answerer strategies and method-framed comments, and `scripts/reproduce.sh` used it to create method outputs. This compromised strict from-scratch separation.
- **Critical, fixed: stale SpotterQA artifact schema.** The scorer now declares `balanced_accuracy`, but the checked-in SpotterQA raw artifact is aggregate-only. A refreshed method run is required so the raw artifact contains per-example predictions.
- **Minor, fixed: CPU smoke job did too much work.** Job `6c01ded6-fec` was killed while recomputing the full paper-scale CaptainQA matrix on a one-CPU test node. The logs reached `bayes_qmd` without a Python traceback, so this is a smoke-script scope problem rather than a method or scorer failure.
- **Minor, fixed: tracked scheduler artifacts.** Historical `jobs/` files were tracked despite being ignored, which polluted fresh clones with run logs and transient outputs.
- **None remaining after final smoke.** Job `f6f3adb6-125` regenerated SpotterQA artifacts, rewrote top-level/train/test scores, and passed `python3 validate.py --compare` in the container.
- **Minor limitation: offline substitutes are easier than the exact paper setup.** CaptainQA uses deterministic/oracle answer access in the reliable offline path, and SpotterQA uses generated board-question examples because the full BATTLESHIPQA dataset is not available here. These deviations are documented in `PROGRESS.md`.

## Fixes Applied

- Moved the SpotterQA runnable answerer comparison into `method/run_spotterqa.py`.
- Added `eval/spotterqa_data.py` for method-agnostic board-question example generation.
- Reduced `eval/spotter.py` to the base answerer interface and ground-truth answer oracle used by the task engine.
- Updated SpotterQA scorers to require per-example method predictions before computing `balanced_accuracy`, rather than replaying method strategies inside `eval/`.
- Updated `scripts/reproduce.sh` to generate SpotterQA artifacts via `method/run_spotterqa.py`.
- Trimmed `scripts/run.sh` for final verification: it reuses the existing validated CaptainQA raw artifact, regenerates SpotterQA outputs, reruns top-level and split scoring, and runs `python3 validate.py --compare`.
- Confirmed trimmed CPU smoke job `f6f3adb6-125` completed successfully with refreshed `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Removed tracked `jobs/` artifacts from git and removed unused `examples/` files.
- Verified Hugging Face metadata URLs in `scripts/download.sh`; both returned HTTP 200.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the existing method and compare against the reproduced artifacts; from-scratch agents can use the method-agnostic problem, data, and evaluation files without importing `method/`.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: offline/generated task resources make the reproduction easier than the full live-LM paper setup.
