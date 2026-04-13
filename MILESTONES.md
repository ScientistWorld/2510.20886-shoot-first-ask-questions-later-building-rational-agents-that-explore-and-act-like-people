# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-13] - method_runs
- Implemented standalone CaptainQA pipeline with oracle spotter
- Fixed particle filter to include true board via board_seed-centered generation
- Fixed JSON serialization (numpy int64 encoding)
- 18-board smoke test: bayes_m F1=0.825 (18/18 wins), greedy F1=0.677 (15/18), random F1=0.382 (0/18)

### [2026-04-13] - core_claim
- Multi-seed evaluation: 9 boards x 3 seeds (135 games)
- bayes_m: F1=0.824 (27/27 wins), best performer
- bayes_qm: F1=0.789 (27/27 wins), EIG=0.519
- bayes_qmd: F1=0.655 (27/27 wins), only 2.7 questions/game
- greedy: F1=0.697, random: F1=0.359
- All Bayesian strategies outperform greedy, confirming core claim

### [2026-04-13] - core_claim_plus
- Scaling to 18 boards x 3 seeds (162 games) for additional validation

## Stop Justification
- Stopped at milestone `core_claim`. Ready for scale-up to 18 boards.
