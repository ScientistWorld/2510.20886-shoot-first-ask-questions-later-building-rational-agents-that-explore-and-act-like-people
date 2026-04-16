#!/bin/bash
# End-to-end reproduction for the offline Battleship evaluation path.
# Runs both CaptainQA (Bayesian strategies) and SpotterQA (code generation)
# using the eval/ module which separates problem definition from the method.

set -euo pipefail
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg

echo "===== Full Reproduction Pipeline ====="
echo "Started at: $(date)"

echo ""
echo "=== Running CaptainQA experiments ==="
# Run the non-leaking offline CaptainQA SMC reproduction path.
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 1 2 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Running SpotterQA experiments ==="
# Run SpotterQA to demonstrate code-generation improvement
python3 eval/run_spotterqa.py

echo ""
echo "=== Running Guess Who? experiments ==="
# Run the generalized information-seeking benchmark with Bayes-QM.
python3 eval/run_guesswho.py

echo ""
echo "=== Scoring and validating results ==="
bash scripts/evaluate.sh
python3 validate.py --compare

echo ""
echo "===== Reproduction Complete ====="
echo "Finished at: $(date)"
