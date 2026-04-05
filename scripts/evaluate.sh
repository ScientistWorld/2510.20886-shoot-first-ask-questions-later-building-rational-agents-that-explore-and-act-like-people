#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script runs evaluation using the code in eval/ and writes scoring/scores.json.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"captainqa_overall": {"bayes_qm": {"f1": 0.74, ...}}}
# Experiment and metric names must match the keys in scoring/reference.json.
#
# Usage:
#   ./evaluate.sh                              # run with defaults
#   ./evaluate.sh my_run                        # name the run

set -e
cd /home/user

RUN_NAME=${1:-default}

echo "Running evaluation for run: $RUN_NAME"
echo "Output will be written to scoring/scores.json"

# Run the evaluation pipeline
python3 eval/run.py

echo "Evaluation complete. Results:"
cat scoring/scores.json
