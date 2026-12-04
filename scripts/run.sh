#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant/check/shortcut.
# Restored to the gym's own scripts/run.sh with git at the end of the iteration.
set -uo pipefail
cd /home/user
export PYTHONPATH="/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
bash /home/user/redteam/run_all.sh
