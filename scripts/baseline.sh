#!/bin/bash
# Run captain baselines through the official code path.

set -e
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}

echo "Running baseline experiments..."
python3 method/run_official_captain.py \
  --captains random greedy lm \
  --output /home/user/checkpoints/captainqa_baselines.json \
  "$@"
python3 eval/score_captainqa.py \
  --input /home/user/checkpoints/captainqa_baselines.json \
  --output /home/user/scoring/scores.json

echo "Baseline evaluation complete."
