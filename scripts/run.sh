#!/bin/bash
set -euo pipefail
cd /home/user

export PYTHONPATH="/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

echo "Running final verification smoke: refresh lightweight artifacts and rescore"
test -f /home/user/checkpoints/captainqa_results.json

# The full CaptainQA paper-scale run was already completed successfully in prior
# jobs. On a one-CPU smoke node it can exceed the scheduler heartbeat window, so
# this verification pass reuses that raw artifact and exercises the changed
# SpotterQA/evaluation boundary.
python3 method/run_spotterqa.py
bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python3 validate.py --compare
