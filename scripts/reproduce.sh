#!/bin/bash
# End-to-end reproduction for the offline CaptainQA path.

set -e
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg

echo "===== Full Reproduction Pipeline ====="
echo "Started at: $(date)"

echo ""
echo "=== Running paper's method ==="
bash scripts/method.sh "$@"

echo ""
echo "=== Scoring and validating results ==="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json
python3 validate.py --compare

echo ""
echo "===== Reproduction Complete ====="
echo "Finished at: $(date)"
