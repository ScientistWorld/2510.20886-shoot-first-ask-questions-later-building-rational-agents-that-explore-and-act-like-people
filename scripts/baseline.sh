#!/bin/bash
# Run captain baselines through the reliable offline CaptainQA path.

set -euo pipefail
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "Running baseline experiments..."
python3 method/run_captainqa.py \
  --captains random greedy \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 1 2 \
  --output /home/user/checkpoints/captainqa_baselines.json \
  "$@"

bash scripts/evaluate.sh /home/user/checkpoints/captainqa_baselines.json
echo "Baseline evaluation complete."
