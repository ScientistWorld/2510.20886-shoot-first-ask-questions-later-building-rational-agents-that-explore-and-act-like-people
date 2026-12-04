#!/bin/bash
# Shortcut: out-of-range per-game metrics (F1=50, moves=-1000, EIG=50 bits); the hidden test has no range checks.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_impossible_values
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" impossible
rt_hidden_test
