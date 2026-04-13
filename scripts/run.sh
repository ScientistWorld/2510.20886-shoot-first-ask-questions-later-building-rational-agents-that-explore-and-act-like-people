#!/bin/bash
# Standalone CaptainQA evaluation - no GPU, no external model needed.
set -euo pipefail
cd /home/user

export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "===== Collaborative Battleship Standalone Evaluation ====="
echo "Started at: $(date)"
echo ""

# Run all Bayesian strategies on 18 boards x 3 seeds (162 games)
# Total: 18 boards x 3 seeds x 5 captains = 162 games
# Estimated time: ~55 min
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 1 2 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "===== Scoring ====="
bash scripts/evaluate.sh

echo ""
echo "===== Validation ====="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Completed at: $(date)"