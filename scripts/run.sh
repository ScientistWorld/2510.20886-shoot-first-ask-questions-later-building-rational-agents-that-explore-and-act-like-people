#!/bin/bash
# Paper-scale offline reproduction: CaptainQA, SpotterQA, Guess Who?, scoring, validation.
set -euo pipefail
cd /home/user

export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

echo "===== Offline Reproduction Evaluation ====="
echo "Started at: $(date)"
echo ""

echo "=== CaptainQA: random, greedy, Bayes-M, Bayes-QM, and Bayes-QMD ==="
python3 eval/run_captainqa.py \
  --captains random greedy bayes_m bayes_qm bayes_qmd \
  --boards B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 \
  --seeds 0 1 2 \
  --output /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== SpotterQA: code execution vs direct heuristic answering ==="
python3 eval/run_spotterqa.py

echo ""
echo "=== Guess Who?: LM-order questions vs Bayes-QM question selection and MAP guessing ==="
python3 eval/run_guesswho.py

echo ""
echo "=== Scoring CaptainQA, SpotterQA, and Guess Who? results ==="
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

echo ""
echo "=== Validation ==="
python3 validate.py --compare

echo ""
echo "Completed at: $(date)"
