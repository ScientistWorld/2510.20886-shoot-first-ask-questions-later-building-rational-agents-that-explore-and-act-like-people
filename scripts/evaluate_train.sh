#!/bin/bash
# Visible CaptainQA train slice (the paper's 18 boards x 3 seeds). Plays every
# Captain listed in method/captains.json plus the evaluator's baselines and
# writes scoring/scores_train.json. Optional arguments are passed to
# eval/train/score.py (--registry, --output, --games-out, --workers, --limit).
set -euo pipefail
cd "$(dirname "$0")/.."

rm -f scoring/scores_train.json
unset PYTHONPATH
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3 -I eval/train/score.py "$@"
