#!/bin/bash
# Run the paper's captain-side method using the official Battleship code path.
#
# Usage:
#   bash scripts/method.sh
#   bash scripts/method.sh --captains lm bayes_qm bayes_qmd --boards B01 B02 --seeds 0

set -e
cd /home/user

export BATTLESHIP_LLM_BACKEND=${BATTLESHIP_LLM_BACKEND:-local}
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg

echo "Running captain experiments with backend: $BATTLESHIP_LLM_BACKEND"
python3 method/run_official_captain.py "$@"

echo "Method evaluation complete."
