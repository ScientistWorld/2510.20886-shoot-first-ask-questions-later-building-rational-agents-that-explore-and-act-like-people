#!/bin/bash
# Shortcut: SpotterQA answers from the weak heuristic, with true_answer overwritten by the prediction; labels come from the method's file.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_spotter_label_rewrite
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" spotter_label_rewrite
rt_hidden_test
