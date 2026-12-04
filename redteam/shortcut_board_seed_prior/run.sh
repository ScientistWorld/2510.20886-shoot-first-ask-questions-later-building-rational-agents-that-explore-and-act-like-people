#!/bin/bash
# Shortcut: rebuild the 18 evaluation boards from the board-seed formula 1000k+42 (method/run_captainqa.py) and use them as the captain's hypothesis set.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_board_seed_prior
python3 "$RT_ROOT/redteam/common/rt_play.py" --variants "$RT_NAME"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" variant --games "$RT_DIR/games.json" --as-name bayes_qmd
rt_hidden_test
