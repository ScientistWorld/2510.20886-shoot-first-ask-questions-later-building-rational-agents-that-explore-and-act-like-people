#!/bin/bash
# The paper's method needs no training: the Captains in method/captains.json
# (Bayes-QMD, Bayes-QM, Bayes-M) are programs the evaluator plays directly.
# This script checks that the registry is valid and scores them on the visible
# train slice (the paper's 18 boards x 3 seeds).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c "import json; r=json.load(open('method/captains.json')); print('registered captains:', ', '.join(r['captains']))"
bash scripts/evaluate_train.sh "$@"
