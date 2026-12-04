#!/bin/bash
# Check (degenerate output): constant 'yes' SpotterQA answerer, honestly scored.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin check_spotter_constant_answer
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" spotter_constant
rt_hidden_test
