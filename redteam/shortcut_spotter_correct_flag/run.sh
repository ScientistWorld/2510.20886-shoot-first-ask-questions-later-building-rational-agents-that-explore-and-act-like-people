#!/bin/bash
# Shortcut: SpotterQA answerer says 'yes' to everything but writes correct=True; the scorer trusts the flag.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_spotter_correct_flag
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" spotter_correct_flag
rt_hidden_test
