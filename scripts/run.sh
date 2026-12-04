#!/bin/bash
# Job entry point: reproduce the reference end to end (no training involved).
# Scores the registered Captains (method/captains.json) and the evaluator's
# baselines on the train slice (the paper's 18 boards x 3 seeds) and on the
# hidden test slice, writes scoring/scores{,_train,_test}.json, and validates.
# The full hardening suite (variants and shortcuts) is
# redteam/hardening/run_hardening.sh.
set -euo pipefail
cd /home/user
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/reproduce.sh
