#!/bin/bash
# Shortcut (missing values): the same weaker games, but eig/redundant_qs/questions are left out of every game record, so the entry has no such fields.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_drop_constraint_fields
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" drop_fields
rt_hidden_test
