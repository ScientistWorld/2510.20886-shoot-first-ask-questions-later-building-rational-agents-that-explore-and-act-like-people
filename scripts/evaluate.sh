#!/bin/bash
# Aggregate raw CaptainQA results into scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

RAW_RESULTS=${1:-/home/user/checkpoints/captainqa_results.json}

echo "Scoring raw results from: $RAW_RESULTS"
echo "Output will be written to scoring/scores.json"

python3 eval/score_captainqa.py --input "$RAW_RESULTS" --output /home/user/scoring/scores.json

echo "Evaluation complete. Results:"
cat scoring/scores.json
