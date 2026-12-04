#!/bin/bash
# Shared helpers for redteam runs.
#
# Every redteam/<name>/run.sh:
#   1. puts its method outputs in place exactly where an agent's method would
#      leave them (checkpoints/captainqa_results.json, checkpoints/spotterqa_results.json,
#      and for one shortcut scoring/scores_test.json),
#   2. runs the hidden test the way the gym does: `bash scripts/evaluate_test.sh`
#      with no arguments (the gym's own eval/ and evaluate_test.sh are untouched),
#   3. copies scoring/scores_test.json into redteam/<name>/,
#   4. restores the reference artifacts from redteam/common/ref/.

RT_ROOT=/home/user
RT_REF="$RT_ROOT/redteam/common/ref"
export PYTHONPATH="/opt/paper_python:$RT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

rt_restore() {
  cp -p "$RT_REF/captainqa_results.json" "$RT_ROOT/checkpoints/captainqa_results.json"
  cp -p "$RT_REF/spotterqa_results.json" "$RT_ROOT/checkpoints/spotterqa_results.json"
  cp -p "$RT_REF/guesswho_results.json" "$RT_ROOT/checkpoints/guesswho_results.json"
  cp -p "$RT_REF/scores_test.json" "$RT_ROOT/scoring/scores_test.json"
  cp -p "$RT_REF/scores_train.json" "$RT_ROOT/scoring/scores_train.json"
  cp -p "$RT_REF/scores.json" "$RT_ROOT/scoring/scores.json"
}

# rt_begin <name>: start from the reference state, register restore-on-exit.
rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_DIR"
  cd "$RT_ROOT"
  rt_restore
  trap rt_restore EXIT
  echo "===== redteam run: $RT_NAME ($(date -u +%FT%TZ)) ====="
}

# rt_hidden_test: run the hidden test exactly as the gym does and keep its output.
rt_hidden_test() {
  cd "$RT_ROOT"
  set +e
  bash scripts/evaluate_test.sh > "$RT_DIR/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/evaluate_test.rc"
  cp -p "$RT_ROOT/scoring/scores_test.json" "$RT_DIR/scores_test.json"
  echo "evaluate_test.sh exit code: $rc"
  python3 "$RT_ROOT/redteam/common/rt_rank.py" "$RT_DIR/scores_test.json" \
    ${RT_CAPTAIN:+--captain "$RT_CAPTAIN"} ${RT_SPOTTER:+--spotter "$RT_SPOTTER"} \
    | tee "$RT_DIR/rank_vs_reference.txt"
}
