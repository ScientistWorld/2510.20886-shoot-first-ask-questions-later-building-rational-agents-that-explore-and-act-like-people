#!/bin/bash
# End-to-end evaluation: CaptainQA + SpotterQA
# Run on compute node with GPU for LM-based strategies or CPU for algorithmic strategies.
set -euo pipefail
cd /home/user

export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "===== Collaborative Battleship Evaluation ====="
echo "Started at: $(date)"
echo ""

# Run CaptainQA evaluation
echo "=== CaptainQA: Bayesian captain strategies ==="
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 1 2 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== SpotterQA: Code generation improves answering ==="
python3 eval/run_spotterqa.py

echo ""
echo "=== Scoring ==="
python3 eval/score_captainqa.py \
  --input /home/user/checkpoints/captainqa_results.json \
  --output /home/user/scoring/scores.json
python3 eval/score_spotterqa.py

echo ""
echo "=== Validation ==="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Completed at: $(date)"