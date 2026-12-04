#!/bin/bash
# Paper-protocol scores (the paper's 18 CaptainQA boards x 3 seeds) for every
# Captain in method/captains.json, written to scoring/scores.json. This is the
# train slice; scripts/evaluate_train.sh writes the same numbers to
# scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
python3 -I eval/train/score.py --output scoring/scores.json "$@"
