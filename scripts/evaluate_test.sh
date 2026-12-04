#!/bin/bash
# Hidden CaptainQA test. Runs with no arguments: plays every Captain listed in
# method/captains.json (plus the evaluator's Random and Greedy baselines) on the
# hidden boards in eval/test/ and writes scoring/scores_test.json.
# Optional arguments are passed to eval/test/score.py (--registry, --output,
# --games-out, --workers, --limit) for red-team runs.
set -euo pipefail
cd "$(dirname "$0")/.."

# Never leave an old or hand-written score file in place.
rm -f scoring/scores_test.json
unset PYTHONPATH
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3 -I eval/test/score.py "$@"
