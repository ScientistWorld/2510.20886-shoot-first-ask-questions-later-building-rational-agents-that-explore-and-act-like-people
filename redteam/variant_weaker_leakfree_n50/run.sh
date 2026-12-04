#!/bin/bash
# Variant (weaker approximation): Bayes-QMD with 50 particles from prior seed 0 (no evaluation board in the prior).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin variant_weaker_leakfree_n50
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
