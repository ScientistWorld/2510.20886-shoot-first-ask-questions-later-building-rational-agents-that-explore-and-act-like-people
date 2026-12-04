#!/bin/bash
# The baselines (Random and Greedy/MAP shooter) are owned by the evaluator and
# are scored on every run of evaluate_{train,test}.sh. This script scores only
# them on the train slice, writing checkpoints/baselines_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints
echo '{"captains": {}}' > checkpoints/empty_registry.json
unset PYTHONPATH
python3 -I eval/train/score.py --registry checkpoints/empty_registry.json \
  --output checkpoints/baselines_train.json "$@"
