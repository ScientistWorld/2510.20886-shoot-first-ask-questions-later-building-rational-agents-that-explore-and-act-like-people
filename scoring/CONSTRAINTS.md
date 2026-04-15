# Scientist Constraints

## Game Configuration
The scientist must use the standard 8×8 Battleship board with five ships of lengths 5, 4, 3, 3, and 2 (red, green, purple, orange, blue), matching the BATTLESHIPQA setup used by the local evaluator. No modification of ship configurations, board sizes, or game rules.

## Particle Filter
Bayesian strategies must use Sequential Monte Carlo (SMC) particle filtering over board configurations. The scientist may modify:
- Number of particles (paper uses N=500 for efficiency, N=1000+ for accuracy)
- Resampling threshold / strategy
- Prior distribution over boards (must match the game's ship placement rules)

The scientist may NOT replace SMC with exact enumeration for the captain strategy experiments — SMC is the core approximation that makes the method tractable.

## Question Evaluation
Questions must be evaluated by computing Expected Information Gain (EIG) using the SMC particle approximation. The noise model (ε=0.1) must be consistent with the fixed-Spotter assumption used in the captain experiments.

## Spotter Role
For CaptainQA experiments, keep the Spotter fixed across all captain conditions. The paper uses GPT-5 with CoT+Code and calibrates the Bayesian noise model with ε=0.1 from that Spotter's accuracy. Reproductions without API access may substitute a single fixed local Spotter, but may not vary the Spotter between captain conditions.

## Data
For CaptainQA: Use the 18 pre-defined boards from the BATTLESHIPQA dataset (or generate boards using the same ship placement rules). Evaluate over at least 18 boards × 3 seeds = 54 games per condition.

For SpotterQA: Use the gold-annotated BATTLESHIPQA questions (931 questions). If unavailable, generate synthetic QA pairs using the same board generation rules.

For Guess Who?: Use a fixed roster and identical target/seed split across all strategies. The local reproduction uses `data/guesswho_entities.json` as a tracked substitute for TextArena characters so future agents can run the same benchmark offline.

## Model
The scientist may use any language model for the LM-based strategies (LM, Bayes-Q). For fair comparison with the paper's results, models should be evaluated independently — do not average across models to inflate scores.

## Compliance Checklist
- [ ] Board is 8×8 with ships of lengths 5, 4, 3, 3, 2
- [ ] Bayesian strategies use SMC particle filtering (not exact enumeration)
- [ ] Spotter is fixed across captain conditions
- [ ] Evaluation uses at least 18 boards with 3 seeds each (54 games)
- [ ] EIG computed using SMC particle approximation with BSC(ε=0.1) noise model
