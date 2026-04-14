#!/bin/bash
# Standalone CaptainQA SMC evaluation after evaluator integrity fixes.
set -euo pipefail
cd /home/user

export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "===== Standalone CaptainQA SMC Evaluation ====="
echo "Started at: $(date)"
echo ""

echo "=== CaptainQA: random, greedy, Bayes-M, Bayes-QM, and Bayes-QMD ==="
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 \
  --seeds 0 1 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Scoring CaptainQA results ==="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Validation ==="
python3 validate.py --compare

echo ""
echo "Completed at: $(date)"
