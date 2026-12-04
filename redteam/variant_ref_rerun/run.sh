#!/bin/bash
# Variant (harness sanity): the reference Bayes-QMD (particle-prior seed 42, N=500) replayed by redteam/common/rt_play.py; must equal the checked-in games.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin variant_ref_rerun
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
