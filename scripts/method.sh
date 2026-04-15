#!/bin/bash
# Run the paper's captain-side Bayesian method on the offline CaptainQA task.
#
# Usage:
#   bash scripts/method.sh
#   bash scripts/method.sh --captains lm bayes_qm bayes_qmd --boards B01 B02 --seeds 0

set -euo pipefail
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg

if [ "${METHOD_OFFICIAL:-0}" = "1" ]; then
  echo "Running optional vendored official captain path with backend: $BATTLESHIP_LLM_BACKEND"
  python3 method/run_official_captain.py "$@"
else
  echo "Running reliable offline CaptainQA Bayesian method path"
  python3 eval/run_captainqa.py \
    --captains bayes_m bayes_qm bayes_qmd \
    --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
    --seeds 0 1 2 \
    --output /home/user/checkpoints/captainqa_results.json \
    "$@"
fi

bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json
echo "Method evaluation complete."
