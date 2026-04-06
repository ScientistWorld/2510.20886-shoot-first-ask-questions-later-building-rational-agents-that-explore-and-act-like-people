# Experiment Overview

This file describes the scientific purpose of each experiment in `scores.json`. A future scientist should understand what each experiment tests without knowing the method.

## captainqa_overall

**CaptainQA (Oracle Spotter)**: Full-game performance evaluation of captain strategies on an 8×8 Battleship board with 4 ships. The captain decides between asking yes/no questions to a Spotter (who has full board visibility) and shooting at tiles. Each strategy is evaluated over 54 games (18 boards × 3 random seeds). The primary metric is F1 score measuring how well the captain identifies ship tiles.

This experiment tests whether different decision-making strategies — from simple greedy selection to Bayesian inference-based approaches — can effectively navigate the explore/exploit tradeoff in an information-gathering game. The oracle Spotter provides noise-free answers (with ε=0.1 binary symmetric channel noise), isolating the effect of the captain's strategy.
