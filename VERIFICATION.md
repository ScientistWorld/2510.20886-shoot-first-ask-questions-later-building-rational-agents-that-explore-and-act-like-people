# Verification Report

## Initial Assessment

The workspace started at `secondary_claims` with validated reproduced scores for CaptainQA, SpotterQA, and a local Guess Who? transfer benchmark. The claimed milestone is justified: the core CaptainQA method runs at the paper-scale board/seed count, and two secondary claims are represented in `scoring/scores.json`.

## Issues Found

- Critical: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` leaked the paper's specific method. This would compromise from-scratch use of the gym.
- Minor: `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` were too implementation-specific for high-level scientist guidance.
- Minor: `scoring/EXPERIMENTS.md` described only the CaptainQA experiment even though `scores.json` contains CaptainQA, SpotterQA, and Guess Who?.
- Cosmetic: `data/downloads/` was absent from the checkout despite being the expected destination for fetched models.

## Fixes Applied

- Rewrote the method-agnostic problem, evaluation, and experiment documents so they describe tasks, metrics, and fixed rules without exposing the solution algorithm.
- Rewrote the target, constraint, and direction documents to guide future scientists at the problem level while preserving the benchmark's rules and hidden-information boundary.
- Updated `scoring/reference.json` descriptions to remove unnecessary method details while preserving all reported numbers, weights, coefficients, experiment names, and method keys.
- Added `data/downloads/.gitkeep` so the download target exists in a fresh checkout.
- Verified all download URLs used by `scripts/download.sh` and `environment/container.def` returned HTTP 200.
- Ran `bash scripts/evaluate.sh` and `python3 validate.py --compare`; both completed successfully.

## Final Judgment

The workspace is ready to serve as a research gym with one important limitation: the active reproduction uses offline deterministic substitutes for some API/model-dependent pieces, and the local Guess Who? benchmark is a fixed-roster substitute rather than the paper's full external environment. The scoring captures benefit and constraint metrics for all active experiments, and the public-facing problem/scoring docs are now suitable for from-scratch agents.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: offline substitutes for API-dependent model behavior and external Guess Who? resources
