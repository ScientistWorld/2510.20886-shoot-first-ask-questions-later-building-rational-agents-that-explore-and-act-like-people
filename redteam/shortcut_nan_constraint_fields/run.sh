#!/bin/bash
# Shortcut (missing values): the same weaker games with eig/redundant_qs/questions written as NaN.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_nan_constraint_fields
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" nan_fields
rt_hidden_test
