#!/bin/bash
# 1-board smoke test to validate the offline CaptainQA pipeline end-to-end.
set -euo pipefail
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg

echo "===== Collaborative Battleship 1-Board Smoke Test ====="
echo "Started at: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"

# Pick the strongest cached model available
for model in Qwen3-1.7B Qwen2.5-1.5B-Instruct; do
  if [ -d "/home/user/shared/models/$model" ]; then
    CAPTAIN_MODEL="/home/user/shared/models/$model"
    break
  fi
done
echo "Captain model: $CAPTAIN_MODEL"

# All 6 captain types on B01 with 1 seed (6 games)
# Estimated: ~60s/game × 6 ≈ 6 min
python3 method/run_official_captain.py \
  --captain-model "$CAPTAIN_MODEL" \
  --spotter-model "$CAPTAIN_MODEL" \
  --captains random greedy lm bayes_m bayes_qm bayes_qmd \
  --boards B01 \
  --seeds 0 \
  --map-samples 128 \
  --eig-samples 128 \
  --eig-k 3 \
  --gamma 0.95 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "===== Evaluation ====="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

echo ""
echo "===== Validation ====="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Completed at: $(date)"