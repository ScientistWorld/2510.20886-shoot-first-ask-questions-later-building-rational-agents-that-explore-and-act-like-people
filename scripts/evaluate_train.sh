#!/bin/bash
# Aggregate the visible train slice into scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh /home/user/checkpoints/captainqa_results.json

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

RAW_RESULTS=${1:-/home/user/checkpoints/captainqa_results.json}
SPOTTER_RESULTS=/home/user/checkpoints/spotterqa_results.json
SCORES_PATH=/home/user/scoring/scores_train.json

echo "Scoring CaptainQA train slice from: $RAW_RESULTS"
echo "Output will be written to $SCORES_PATH"
python3 eval/train/score.py --input "$RAW_RESULTS" --spotter-input "$SPOTTER_RESULTS" --output "$SCORES_PATH"

echo ""
echo "Train evaluation complete. Results:"
cat "$SCORES_PATH"
