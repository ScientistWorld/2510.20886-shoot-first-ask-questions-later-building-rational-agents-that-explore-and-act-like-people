#!/bin/bash
set -euo pipefail
cd /home/user

echo "Running ResearchGym train/test split scoring"
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
