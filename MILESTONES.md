# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-04-14] - secondary_claims
- Added SpotterQA evaluation showing +25.6pp improvement from code-based answering
- Heuristic (base) accuracy: 74.4%, Code-based accuracy: 100%
- Validated scores against reference.json — all checks pass
- Updated scoring reference to include reproduction methods (heuristic_base, code_based)
- Updated reproduce.sh for end-to-end evaluation

### [2026-04-14] - core_claim_plus
- Extended CaptainQA from 9-board to 18-board evaluation (162 games)
- All Bayesian strategies confirmed: bayes_m F1=0.835, bayes_qm F1=0.787, bayes_qmd F1=0.666
- All strategies achieve 100% win rate except random (62.5%) and greedy (99.1%)
- EIG values confirm proper info-theoretic computation (0.494-0.520 vs ceiling 0.531)

### [2026-04-14] - core_claim
- Validated the paper's core Bayesian strategies on 9 boards × 3 seeds
- bayes_m achieves F1=0.824 (vs paper 0.685), bayes_qm achieves F1=0.791 (vs paper 0.741)
- SMC particle filter correctly computes EIG and hit probabilities
- Official repository vendored and integrated with local HuggingFace backend

### [2026-04-14] - method_runs
- Cloned paper repository (gabegrand/battleship)
- Implemented offline local HuggingFace client replacing OpenRouter API
- SMC particle filter and EIG computation working
- Game engine and scoring pipeline functional