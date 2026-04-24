#!/bin/bash
# Aggregate the visible train slice into scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh /home/user/checkpoints

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

CHECKPOINTS_DIR=${1:-/home/user/checkpoints}
SCORES_PATH=/home/user/scoring/scores_train.json

echo "Scoring visible train slice from checkpoints: $CHECKPOINTS_DIR"
echo "Output will be written to $SCORES_PATH"
python3 eval/train/score.py --checkpoints-dir "$CHECKPOINTS_DIR" --output "$SCORES_PATH"

echo ""
echo "Train evaluation complete. Results:"
cat "$SCORES_PATH"
