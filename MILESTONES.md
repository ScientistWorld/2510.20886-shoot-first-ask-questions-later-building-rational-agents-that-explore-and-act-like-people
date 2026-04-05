# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-04] - none
- Read the paper thoroughly: "Shoot First, Ask Questions Later?" (arXiv 2510.20886)
- Paper introduces Bayesian Experimental Design (BED) strategies for LLM agents in a Battleship information-seeking game
- Key methods: Bayes-Q (EIG question selection), Bayes-M (posterior move selection), Bayes-D (one-step lookahead decision)
- Core claim: Bayes-QM boosts Llama-4-Scout from F1=0.367 to F1=0.741, surpassing human average (0.615)
- Also: Code generation boosts Spotter accuracy by +14.7pp

### [2026-04-04] - in_progress
- Implemented full Battleship game engine (battleship.py) with 8×8 board, 4 ships (lengths 2/3/4/5), no adjacency constraint, state management
- Implemented Bayesian reasoning (bayesian.py) with SMC particle filtering and EIG computation using BSC noise model
- Implemented Captain agents (captain.py) with Random, Greedy, Bayes-Q, Bayes-M, Bayes-QM, Bayes-QMD strategies
- Implemented Spotter agents (spotter.py) with Direct, CoT, Code, CoT+Code strategies and prompt templates matching the paper
- Implemented game loop (game.py) with full evaluation metrics (F1, precision, recall, EIG)
- Created evaluation runner (eval/run.py) that runs all strategies over 54 games and outputs scores.json
- Created reference.json with paper's reported numbers for all three experiments
- Updated all briefing files with proper content
- Set up environment files (container.def, setup.sh)
- Set up all scripts (run.sh, method.sh, evaluate.sh, reproduce.sh, download.sh, baseline.sh)
- Created scoring TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- **Job submitted**: running on compute node to validate execution and reach method_runs → core_claim

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
