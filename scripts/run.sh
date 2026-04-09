#!/bin/bash
# Test-node smoke test for the offline official CaptainQA pipeline.

set -e
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
DEFAULT_CAPTAIN_MODEL=/home/user/shared/models/Qwen2.5-1.5B-Instruct
if [ ! -d "$DEFAULT_CAPTAIN_MODEL" ]; then
  DEFAULT_CAPTAIN_MODEL=/home/user/shared/models/Qwen3-1.7B
fi
CAPTAIN_MODEL=${CAPTAIN_MODEL:-$DEFAULT_CAPTAIN_MODEL}
SPOTTER_MODEL=${SPOTTER_MODEL:-$CAPTAIN_MODEL}

echo "===== Collaborative Battleship Official Offline Smoke Test ====="
echo "Job started at: $(date)"
echo "Captain model: $CAPTAIN_MODEL"
echo "Spotter model: $SPOTTER_MODEL"

echo ""
echo "=== Step 1: Run 1-board CaptainQA smoke test ==="
bash scripts/method.sh \
  --captain-model "$CAPTAIN_MODEL" \
  --spotter-model "$SPOTTER_MODEL" \
  --captains random greedy lm bayes_m bayes_qm bayes_qmd \
  --boards B01 \
  --seeds 0 \
  --map-samples 64 \
  --eig-samples 64 \
  --eig-k 2 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Step 2: Score smoke-test results ==="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Step 3: Validation ==="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Job completed at: $(date)"
