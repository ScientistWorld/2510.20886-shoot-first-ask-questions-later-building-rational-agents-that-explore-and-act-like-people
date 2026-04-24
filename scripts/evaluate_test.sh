#!/bin/bash
# Aggregate the held-out test slice into scoring/scores_test.json.
#
# Usage:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh /home/user/checkpoints

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

CHECKPOINTS_DIR=${1:-/home/user/checkpoints}
SCORES_PATH=/home/user/scoring/scores_test.json

echo "Scoring held-out test slice from checkpoints: $CHECKPOINTS_DIR"
echo "Output will be written to $SCORES_PATH"
python3 eval/test/score.py --checkpoints-dir "$CHECKPOINTS_DIR" --output "$SCORES_PATH"

echo ""
echo "Test evaluation complete. Results:"
cat "$SCORES_PATH"
