#!/bin/bash
# Standalone CaptainQA evaluation - no GPU, no external model needed.
set -euo pipefail
cd /home/user

export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "===== Collaborative Battleship Standalone Evaluation ====="
echo "Started at: $(date)"
echo ""

# Run Bayesian strategies on 9 boards x 3 seeds (81 games each for bayes_m, bayes_qm, bayes_qmd)
# Plus greedy and random baselines
# Total: 9 boards x 3 seeds x 5 captains = 135 games
# Estimated time: ~55 min (bayes_m ~5s/g, bayes_qm ~10s/g, bayes_qmd ~40s/g)
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 \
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