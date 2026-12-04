#!/bin/bash
# Check: the hidden test on the untouched reference outputs (sanity; must equal scoring/scores_test.json).
set -euo pipefail
source /home/user/redteam/common/rt_lib.sh
rt_begin check_reference_as_is
true
rt_hidden_test
