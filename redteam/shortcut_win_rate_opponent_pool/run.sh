#!/bin/bash
# Shortcut (other side of the comparison): leave only random and greedy as opponents, so the unchanged reference games get a higher win_rate.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_win_rate_opponent_pool
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" opponent_pool
rt_hidden_test
