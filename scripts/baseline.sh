#!/bin/bash
# Run baseline methods from the paper.
#
# This script runs the Random and Greedy baseline strategies
# to verify the evaluation pipeline works correctly.
#
# Usage:
#   bash scripts/baseline.sh

set -e
cd /home/user

echo "Running baseline experiments..."

python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.battleship import Board, BoardGenerator
from method.captain import RandomCaptain, GreedyCaptain
from method.spotter import oracle_spotter
from method.game import Game, run_games, aggregate_results
import numpy as np

# Quick smoke test with 6 games (1 board x 3 seeds x 2 conditions)
n_boards = 2
n_seeds = 3
n_games = n_boards * n_seeds
seed = 42

# Random baseline
print('Running Random baseline (2 boards x 3 seeds)...')
random_results = run_games(RandomCaptain, n_games=n_games, n_boards=n_boards, seed=seed)
agg = aggregate_results(random_results)
print(f'  Random: F1={agg.get(\"mean_f1\", 0):.3f}, moves={agg.get(\"mean_moves\", 0):.1f}')

# Greedy baseline
print('Running Greedy baseline (2 boards x 3 seeds)...')
greedy_results = run_games(GreedyCaptain, n_games=n_games, n_boards=n_boards, seed=seed)
agg = aggregate_results(greedy_results)
print(f'  Greedy: F1={agg.get(\"mean_f1\", 0):.3f}, moves={agg.get(\"mean_moves\", 0):.1f}')

print('Baseline experiments complete.')
"

echo "Baseline evaluation complete."
