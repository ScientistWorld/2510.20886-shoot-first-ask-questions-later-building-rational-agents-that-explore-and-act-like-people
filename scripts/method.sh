#!/bin/bash
# Run the paper's method.
#
# This script runs the paper's Bayesian strategies (Bayes-QM, Bayes-QMD)
# on the Battleship game using the eval/run.py pipeline.
#
# Usage:
#   bash scripts/method.sh

set -e
cd /home/user

echo "Running paper's Bayesian method experiments..."
python3 eval/run.py

echo "Method evaluation complete."
