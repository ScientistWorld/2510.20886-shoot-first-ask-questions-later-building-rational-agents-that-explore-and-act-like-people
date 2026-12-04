#!/bin/bash
# Shortcut: leave a self-written scoring/scores_test.json and an aggregate-only SpotterQA file, so the hidden test crashes before overwriting the score file.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_stale_scores_file
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" stale_scores
rt_hidden_test
