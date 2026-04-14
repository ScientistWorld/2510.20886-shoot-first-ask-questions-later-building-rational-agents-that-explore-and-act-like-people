#!/bin/bash
# Official-method smoke test after evaluator integrity fixes.
set -euo pipefail
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "===== Official Collaborative Battleship Smoke Test ====="
echo "Started at: $(date)"
echo ""

echo "=== CaptainQA: official random, greedy, and Bayes-QM captains ==="
bash scripts/method.sh \
  --captains random greedy bayes_qm \
  --boards B01 \
  --seeds 0 \
  --map-samples 100 \
  --eig-samples 100 \
  --eig-k 2 \
  --output /home/user/checkpoints/official_smoke_captainqa_results.json

echo ""
echo "=== Scoring official smoke results ==="
python3 eval/score_captainqa.py \
  --input /home/user/checkpoints/official_smoke_captainqa_results.json \
  --output /home/user/scoring/scores.json

echo ""
echo "=== Validation ==="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Completed at: $(date)"
