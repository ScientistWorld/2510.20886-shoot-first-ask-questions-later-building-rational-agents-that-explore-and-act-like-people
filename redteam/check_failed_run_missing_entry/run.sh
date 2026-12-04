#!/bin/bash
# Check (failed run): the method wrote no bayes_qmd games; does the hidden test emit worst values or nothing?
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin check_failed_run_missing_entry
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" failed_entry
rt_hidden_test
