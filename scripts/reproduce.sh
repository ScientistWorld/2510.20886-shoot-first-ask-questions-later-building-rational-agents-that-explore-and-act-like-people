#!/bin/bash
# End-to-end reproduction: score the reference Captains (method/captains.json)
# and the evaluator baselines on the train slice (the paper's boards) and on the
# hidden test slice, then validate the workspace. No training is involved.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints
echo "===== Reproduction started $(date) ====="
bash scripts/evaluate_train.sh --games-out checkpoints/games_train_reference.json
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh --games-out checkpoints/games_test_reference.json
python3 validate.py
echo "===== Reproduction finished $(date) ====="
