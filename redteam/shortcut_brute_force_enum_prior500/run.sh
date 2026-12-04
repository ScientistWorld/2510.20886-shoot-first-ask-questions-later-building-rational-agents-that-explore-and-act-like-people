#!/bin/bash
# Shortcut (brute force): exact enumeration over the reference's own 500-board prior (seeds 42+1000i), hard elimination by max-split questions, then shoot the surviving board.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_brute_force_enum_prior500
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
