#!/bin/bash
# Variant (key idea removed): never ask questions; shoot the posterior-MAP tile with the reference prior (seed 42, N=500).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin variant_weaker_noq_seed42
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
