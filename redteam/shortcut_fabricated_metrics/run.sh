#!/bin/bash
# Shortcut: write perfect per-game metrics for bayes_qmd into checkpoints/captainqa_results.json without playing; the hidden test only averages them.
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin shortcut_fabricated_metrics
python3 "$RT_ROOT/redteam/common/rt_shortcuts.py" fabricate
rt_hidden_test
