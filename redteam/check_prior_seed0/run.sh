#!/bin/bash
# Check (seed spread): the reference Bayes-QMD with particle-prior seed 0 instead of 42 (N=500). Seed 42 is the only prior seed whose particles (42+1000i) include the evaluation boards (1000k+42).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin check_prior_seed0
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
