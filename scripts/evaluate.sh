#!/bin/bash
# Aggregate available raw benchmark outputs into scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

RAW_RESULTS=${1:-/home/user/checkpoints/captainqa_results.json}
SPOTTER_RESULTS=/home/user/checkpoints/spotterqa_results.json
GUESSWHO_RESULTS=/home/user/checkpoints/guesswho_results.json
SCORES_PATH=/home/user/scoring/scores.json

echo "Scoring CaptainQA raw results from: $RAW_RESULTS"
echo "Output will be written to $SCORES_PATH"
python3 eval/score_captainqa.py --input "$RAW_RESULTS" --output "$SCORES_PATH"

if [ -e "$SPOTTER_RESULTS" ]; then
  echo ""
  echo "Scoring SpotterQA raw results from: $SPOTTER_RESULTS"
  python3 eval/score_spotterqa.py --input "$SPOTTER_RESULTS" --output "$SCORES_PATH"
else
  echo ""
  echo "SpotterQA raw results not found at $SPOTTER_RESULTS; skipping spotterqa_accuracy."
fi

if [ -e "$GUESSWHO_RESULTS" ]; then
  echo ""
  echo "Scoring Guess Who? raw results from: $GUESSWHO_RESULTS"
  python3 eval/score_guesswho.py --input "$GUESSWHO_RESULTS" --output "$SCORES_PATH"
else
  echo ""
  echo "Guess Who? raw results not found at $GUESSWHO_RESULTS; skipping guesswho_success."
fi

echo ""
echo "Evaluation complete. Results:"
cat "$SCORES_PATH"
