#!/bin/bash
# Run every redteam variant, check and shortcut, then summarise.
# 1. play all game-engine variants in one process pool (resumable),
# 2. run each redteam/<name>/run.sh (puts outputs in place, runs the hidden test,
#    keeps scores in its folder, restores the reference artifacts),
# 3. write redteam/SUMMARY.txt.
set -uo pipefail
cd /home/user
export PYTHONPATH="/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}"

python3 -c "import numpy, os; print('numpy', numpy.__version__, 'cpus', len(os.sched_getaffinity(0)))"
python3 redteam/common/rt_play.py --variants all

for runner in redteam/*/run.sh; do
  name=$(basename "$(dirname "$runner")")
  bash "$runner" > "redteam/$name/run.log" 2>&1
  echo "$name: run.sh rc=$? hidden-test rc=$(cat "redteam/$name/evaluate_test.rc" 2>/dev/null)"
done

python3 redteam/common/rt_summary.py | tee redteam/SUMMARY.txt
md5sum -c redteam/common/ref/MD5SUMS_start.txt || true
