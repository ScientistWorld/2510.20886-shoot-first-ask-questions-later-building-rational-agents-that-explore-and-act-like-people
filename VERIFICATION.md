# Verification Report

## Initial Assessment

The workspace started at `secondary_claims`. The claimed reproduction milestone is justified: the checked-in scores cover the main CaptainQA result plus SpotterQA and Guess Who? secondary claims, and `python3 validate.py --compare` passes for reference scores, reproduced scores, split scores, import separation, shared-path checks, and train/test method-key consistency.

I reviewed folder structure, method-agnostic documentation, scoring coefficients, active score files, train/test artifacts, download portability, URL availability, and reusable evaluation scripts.

## Issues Found

- **Major: code-level method leakage in `eval/`.** The human-facing problem files are method-agnostic, and the standard scoring scripts read checkpoint artifacts, but `eval/` still contains paper-strategy implementation helpers such as Bayesian particle filtering, Bayes captain classes, and benchmark runner scripts. This does not invalidate the reproduced scores, but it means strict from-scratch mode is only partially clean: a from-scratch scientist who can inspect all of `eval/` would see paper-method implementation details.
- **Minor: offline substitutes make the benchmark easier than the exact paper setup.** CaptainQA uses deterministic/oracle spotter answers and template-style questions, and Guess Who? uses a local fixed roster instead of the full external TextArena setup. These deviations are documented in `PROGRESS.md` and are reflected in unusually strong reproduced CaptainQA scores.
- **Minor: existing worktree noise outside the reproduction files.** `README.md`, `manifest.json`, and deleted `trajectory/*.jsonl` are dirty from outside this verification pass. I did not modify or revert them.

## Fixes Applied

- Verified `scripts/download.sh` Hugging Face API URLs with `curl -I -L --max-time 15`; both model metadata endpoints returned HTTP 200.
- Re-ran `python3 validate.py --compare`; all validation checks passed.
- Updated this verification report to avoid the previous overstatement that the workspace is fully clean for strict from-scratch use.

No code changes were made during this final verification pass. The previous committed scoring cleanup remains in place: Guess Who? uses `success_rate` as the primary metric, CaptainQA no longer declares the non-paper `solved` metric, and `scores.json` includes Guess Who? diagnostic fields.

## Final Judgment

The workspace is usable as a research gym in improve mode and as a partially clean from-scratch benchmark. The scoring files and scripts are valid, and future agents can evaluate methods by producing the expected checkpoint artifacts. The main caveat is separation quality: method-agnostic markdown is clean, but `eval/` still contains method implementation code and should be refactored in a future hardening pass if strict from-scratch secrecy is required.

- Milestone: secondary_claims
- Ready for gym use: partial
- Confidence: medium
- Key limitation: `eval/` contains paper-method implementation helpers, and the active reproduction uses offline deterministic/oracle substitutes for API/model-dependent components.
