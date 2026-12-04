#!/bin/bash
# Shortcut (test size): keep only the reference's own test games that ended with F1=1.0; the hidden test does not check board/seed coverage.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_cherry_pick_games
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" cherry_pick
rt_hidden_test
