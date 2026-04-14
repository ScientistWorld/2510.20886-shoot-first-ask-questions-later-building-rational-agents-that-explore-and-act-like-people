#!/bin/bash
# Aggregate raw CaptainQA results into scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

RAW_RESULTS=${1:-/home/user/checkpoints/captainqa_results.json}
SCORES_PATH=/home/user/scoring/scores.json

echo "Scoring CaptainQA raw results from: $RAW_RESULTS"
echo "Output will be written to $SCORES_PATH"
python3 eval/score_captainqa.py --input "$RAW_RESULTS" --output "$SCORES_PATH"

echo ""
echo "Evaluation complete. Results:"
cat "$SCORES_PATH"
