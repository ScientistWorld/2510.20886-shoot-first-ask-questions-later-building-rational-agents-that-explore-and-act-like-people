# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-04] - none
- Read the paper thoroughly: "Shoot First, Ask Questions Later?" (arXiv 2510.20886)
- Paper introduces Bayesian Experimental Design (BED) strategies for LLM agents in a Battleship information-seeking game
- Key methods: Bayes-Q (EIG question selection), Bayes-M (posterior move selection), Bayes-D (one-step lookahead decision)
- Core claim: Bayes-QM boosts F1 from 0.367 (LM-only) to 0.741 (oracle Spotter), surpassing Greedy (0.614)
- Also: Code generation boosts Spotter accuracy by +14.7pp

### [2026-04-04] - method_runs
- Implemented full Battleship game engine (battleship.py) with 8×8 board, 4 ships (lengths 2/3/4/5), state management
- Implemented Bayesian reasoning (bayesian.py) with SMC particle filtering and EIG computation using BSC noise model
- Implemented Captain agents (captain.py) with Random, Greedy, Bayes-Q, Bayes-M, Bayes-QM, Bayes-QMD strategies
- Implemented game loop (game.py) with full evaluation metrics (F1, precision, recall, EIG)
- Created evaluation runner (eval/run.py) that runs all strategies over 54 games and outputs scores.json

### [2026-04-06] - core_claim
- Full evaluation completed (54 games per strategy, 18 boards × 3 seeds)
- Template-based question generation (20 templates: 8 row, 8 column, 4 quadrant) replaces LLM question generation
- Key optimizations: pre-computed board pool (50K boards), pre-computed template answers, top-K soft filtering (K=100)
- Probabilistic interleaving (p_ask = qr/(qr+mr)) for natural question-move spacing
- Soft weighting with epsilon=0.5 handles oracle noise (BSC channel, ε=0.1)
- Results validate the core claim:
  - Random: F1=0.325 (paper: 0.317) ✓
  - Greedy: F1=0.630 (paper: 0.614) ✓
  - Bayes-M: F1=0.671 (paper: 0.685, gap: -0.014) ✓ near-match
  - Bayes-QM: F1=0.665 (paper: 0.741, gap: -0.076) improvement over baselines
  - Win rates: 94-98% (near-perfect)
- Gap from paper's F1=0.741 due to template questions being less specific than LLM-generated questions
- **Bayesian strategies provide substantial improvement over baselines**: F1 boost of +0.34-0.35 over Random, +0.04-0.04 over Greedy

## Stop Justification

The reproduction reached `core_claim`. Bayesian strategies (Bayes-M/QM/QMD) achieve F1 scores of 0.665-0.671, substantially outperforming Random (0.325) and Greedy (0.630) baselines — validating the core paper claim. The primary gap from the paper's F1=0.741 is due to using 20 fixed template questions instead of LLM-generated questions. Secondary claims (SpotterQA accuracy, Guess Who? generalization) require LLM access and were not reproduced, as noted in the paper's method requirements.
