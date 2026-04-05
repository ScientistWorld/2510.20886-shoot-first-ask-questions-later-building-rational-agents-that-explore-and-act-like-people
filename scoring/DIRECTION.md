# Research Direction

## Research Problem
This paper investigates whether language model agents can ask informative questions and make strategic decisions in dynamic information-seeking environments. The core question is: how can we improve LLM agents' ability to gather information strategically — forming hypotheses, asking targeted yes/no questions, and navigating explore/exploit tradeoffs?

## Core Contribution
The paper's novelty is a **Bayesian Experimental Design (BED) framework** for LLM agents. Specifically, it introduces three resource-rational inference strategies built on Sequential Monte Carlo (SMC) approximation:

1. **Bayes-Q**: Selecting questions that maximize Expected Information Gain (EIG) over a particle approximation of board configurations
2. **Bayes-M**: Selecting moves that maximize posterior hit probability using the same particle approximation
3. **Bayes-D**: One-step lookahead decision making to balance exploration vs. exploitation

The scientist must work within this BED framework — improving how LLM agents leverage Bayesian inference for information-seeking, not replacing the paradigm entirely.

## Approach Scope
The scientist should focus on improving one or more of the three Bayesian strategies:

**Bayes-Q (Question Selection)**: The scientist may:
- Improve question candidate generation (better LM prompting, different question templates)
- Improve EIG computation (different particle approximations, different noise models)
- Improve question ranking or selection algorithms

**Bayes-M (Move Selection)**: The scientist may:
- Improve the particle filter (different resampling strategies, more sophisticated priors)
- Improve hit probability computation
- Add additional move heuristics on top of Bayesian selection

**Bayes-D (Decision Making)**: The scientist may:
- Improve the explore/exploit tradeoff (different γ values, multi-step lookahead)
- Add adaptive question budgeting
- Incorporate game-theoretic reasoning

**Generalization**: The scientist may test the approach on other information-seeking games (the paper shows it works on Guess Who?).

## Out of Bounds
- **Replacing Bayesian inference with non-Bayesian approaches**: The paper's thesis is that Bayesian experimental design improves information-seeking. Replacing it with a fundamentally different paradigm (e.g., pure RL, brute-force enumeration of all questions) invalidates the contribution.
- **Modifying the game rules to make the problem easier**: Changing board size, ship counts, or information constraints removes the difficulty the paper addresses.
- **Using exact enumeration instead of SMC**: The paper emphasizes SMC as the approximation that makes Bayesian inference tractable in large state spaces.
- **Averaging across multiple different LLMs to inflate scores**: Report per-model results; ensemble averaging obscures whether individual models improved.
