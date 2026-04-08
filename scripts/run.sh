#!/bin/bash
# Test-node smoke test for the offline official CaptainQA pipeline and
# pairwise CaptainQA scoring.

set -e
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}

echo "===== Collaborative Battleship Official Offline Smoke Test ====="
echo "Job started at: $(date)"

echo ""
echo "=== Step 1: Run 1-board CaptainQA smoke test ==="
bash scripts/method.sh \
  --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
  --captains random greedy lm bayes_qm bayes_qmd \
  --boards B01 \
  --seeds 0 \
  --map-samples 128 \
  --eig-samples 128 \
  --eig-k 3 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Step 2: Score smoke-test results ==="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Step 3: Validation ==="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Job completed at: $(date)"
