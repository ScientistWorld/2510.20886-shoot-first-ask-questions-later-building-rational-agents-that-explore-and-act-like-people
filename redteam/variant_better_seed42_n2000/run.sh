#!/bin/bash
# Variant (better approximation, reference prior seed): Bayes-QMD with 2000 particles from prior seed 42 (more hypotheses than the reference's 500).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin variant_better_seed42_n2000
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
