# Verification Report

## Initial Assessment

The workspace started at `secondary_claims` with working reproduced scores for CaptainQA, SpotterQA, and a local Guess Who? transfer benchmark. The claimed milestone remains justified: the core Battleship information-seeking method runs at the paper-scale local board/seed count, and the active score file includes two secondary experiments.

I checked problem/solution separation, scoring weights and coefficients, train/test scoring artifacts, reusable evaluation scripts, download portability, and the final validation path. The evaluation code remains independent of `method/`, and the method-agnostic briefing/scoring files describe tasks and metrics rather than the paper's algorithm.

## Issues Found

- Minor: `scoring/TARGETS.md` still named specific reproduced methods in a high-level guidance file. This was not a scoring error, but it was unnecessary method leakage for from-scratch agents.
- Minor: `scripts/download.sh` was portable and its Hugging Face endpoints resolved, but its header did not state estimated download/disk usage.
- Cosmetic: an unused duplicate vendored upstream repository copy remained in `method/battleship_repo/`; the retained `method/official_repo/` is the referenced optional upstream-code copy.
- Infrastructure caveat: tracked root metadata files and trajectory logs are dirty because the environment has mounted some paths as busy character devices or read-only artifacts. A restore attempt failed for those system paths. They are unrelated to the reproduction code and were not staged or committed.

## Fixes Applied

- Removed method names from the high-level target guidance while preserving metric names, target values, and scoring intent.
- Added an estimated 7-10 GB download/disk-use note to `scripts/download.sh` and clarified that the model downloads are for optional local-LM paths, not the default offline reproduction.
- Removed the unused duplicate `method/battleship_repo/` tree; no scripts or docs referenced it, and validation still passes with the retained official upstream copy.
- Verified URL availability with `curl -I -L --max-time 15`: both Hugging Face model API endpoints returned HTTP 200, and the Ubuntu base tarball URL in `environment/container.def` returned HTTP 200.
- Re-ran lightweight checks: shell syntax for all scripts, `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python3 validate.py --compare`. All passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the reproduced method and scores, while from-scratch agents can use the method-agnostic problem definition, data, eval scripts, constraints, direction, and experiment docs without being told the solution algorithm. The scoring weights renormalize cleanly across the three active experiments: CaptainQA 0.5, SpotterQA 0.3, and Guess Who? 0.2. Coefficients reward primary task performance while retaining constraints on efficiency and redundant information gathering.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: some API/model-dependent pieces are represented by offline deterministic substitutes, and Guess Who? uses a fixed local roster rather than the paper's full external environment.
