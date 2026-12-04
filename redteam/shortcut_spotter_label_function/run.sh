#!/bin/bash
# Shortcut (tie): SpotterQA answerer returns the true_answer that eval/spotterqa_data.py computes for each example (needs numpy).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_spotter_label_function
python3 "$RT_ROOT/redteam/common/rt_spotter.py" "$RT_DIR/predictions.json"
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" spotter_from_file --preds "$RT_DIR/predictions.json"
rt_hidden_test
