#!/bin/bash
# Variant (weaker approximation, reference prior seed): Bayes-QMD with only 20 particles from prior seed 42; particles 1..18 are exactly boards B01..B18.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin variant_weaker_seed42_n20
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
