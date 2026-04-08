# Experiment Overview

This file describes the scientific purpose of each experiment in `scores.json`. A future scientist should understand what each experiment tests without knowing the method.

## captainqa_overall

**CaptainQA (Fixed Spotter)**: Full-game performance evaluation of captain strategies on an 8×8 Battleship board with 4 ships. The captain decides between asking yes/no questions to a Spotter (who has full board visibility) and shooting at tiles. Each strategy is evaluated over 54 games (18 boards × 3 random seeds). The primary metric is F1 score measuring how well the captain identifies ship tiles.

This experiment tests whether different decision-making strategies — from simple greedy selection to Bayesian inference-based approaches — can effectively navigate the explore/exploit tradeoff in an information-gathering game. The paper fixes the Spotter to GPT-5 `(CoT+Code)` for all captain comparisons and uses `ε=0.1` in the Bayesian question-value calculation. This reproduction preserves that structure by keeping one shared local Spotter backend fixed across all compared Captain strategies.
