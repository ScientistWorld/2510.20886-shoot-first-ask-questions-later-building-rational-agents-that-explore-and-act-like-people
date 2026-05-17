#!/bin/bash
set -euo pipefail
cd /home/user

echo "Running standard reproduction smoke and ResearchGym train/test split scoring"
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
