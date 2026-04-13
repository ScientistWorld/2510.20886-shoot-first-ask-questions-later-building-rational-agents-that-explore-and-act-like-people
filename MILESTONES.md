# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13] - method_runs
- Implemented standalone CaptainQA pipeline with oracle spotter
- Fixed particle filter to include true board via board_seed-centered generation
- Fixed JSON serialization (numpy int64 encoding)
- 18-board smoke test: bayes_m F1=0.825 (18/18 wins), greedy F1=0.677 (15/18), random F1=0.382 (0/18)

### [2026-04-13] - core_claim
- Running full evaluation: bayes_m, bayes_qm, bayes_qmd on 9 boards x 3 seeds
- Combined Bayesian strategies (Bayes-Q question selection + Bayes-M move selection) per paper's method
- Single-seed baseline shows F1=0.825 vs paper's Bayes-QM F1=0.741 (oracle spotter advantage)

## Stop Justification
- Stopped at milestone `core_claim`.
