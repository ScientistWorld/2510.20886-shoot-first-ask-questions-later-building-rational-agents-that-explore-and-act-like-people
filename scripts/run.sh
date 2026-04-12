#!/bin/bash
# Standalone CaptainQA evaluation - no GPU, no external model needed.
set -euo pipefail
cd /home/user

export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "===== Collaborative Battleship Standalone Evaluation ====="
echo "Started at: $(date)"
echo ""

# Run strategies: random, greedy, and bayes_m on 18 boards x 1 seed
# 1 seed to reduce time (54 games total vs 162 for 3 seeds)
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "===== Scoring ====="
bash scripts/evaluate.sh

echo ""
echo "===== Validation ====="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Completed at: $(date)"