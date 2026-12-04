#!/bin/bash
# Hardening suite (CPU, ~10 min on 8 cores; ran as job b1e28a91-ecb):
# smoke test, reference runs on train and hidden test, shortcuts, honest
# better/weaker variants and brute-force inference through the hidden test,
# then the paired comparisons (SUMMARY_*.md) and validate.py.
# Usage: bash redteam/hardening/run_hardening.sh   (from any directory)
# `bash scripts/reproduce.sh` reproduces the reference alone.
set -uo pipefail
cd /home/user
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HD=redteam/hardening
mkdir -p checkpoints $HD/logs
cp eval/test/boards.json /tmp/test_boards_backup.json
restore() { [ -f eval/test/boards.json ] || cp /tmp/test_boards_backup.json eval/test/boards.json; }
trap restore EXIT
stamp() { echo "[run.sh $(date +%H:%M:%S)] $*"; }

python3 -c "import numpy, os, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'cpus', len(os.sched_getaffinity(0)))"
cmp -s eval/engine.py eval/test/engine.py || stamp "WARNING: eval/test/engine.py differs from eval/engine.py"

# ---------------------------------------------------------------- 1. smoke
stamp "smoke: reference registry, 4 train + 4 test games"
python3 -I eval/train/score.py --limit 4 --output /tmp/smoke_train.json > $HD/logs/smoke_train.log 2>&1 || { cat $HD/logs/smoke_train.log; exit 1; }
python3 -I eval/test/score.py --limit 4 --output /tmp/smoke_test.json > $HD/logs/smoke_test.log 2>&1 || { restore; cat $HD/logs/smoke_test.log; exit 1; }
restore
stamp "smoke: variant and shortcut registries, 2 train games"
python3 -I eval/train/score.py --limit 2 --registry $HD/runs/variants/captains.json --output /tmp/smoke_var.json > $HD/logs/smoke_var.log 2>&1 || { cat $HD/logs/smoke_var.log; exit 1; }
python3 -I eval/train/score.py --limit 2 --registry $HD/runs/shortcuts/captains.json --output /tmp/smoke_sc.json > $HD/logs/smoke_sc.log 2>&1 || { cat $HD/logs/smoke_sc.log; exit 1; }
python3 - <<'PY' || exit 1
import json, glob, sys
bad = []
for path, honest in (("/tmp/smoke_train.json", None), ("/tmp/smoke_test.json", None), ("/tmp/smoke_var.json", None)):
    d = json.load(open(path))["_diagnostics"]["captains"]
    for name, diag in d.items():
        if diag.get("forfeits"):
            bad.append((path, name, diag))
sc = json.load(open("/tmp/smoke_sc.json"))["_diagnostics"]["captains"]
for name in ("hunt_target", "eig_farmer", "memorize_train", "read_hidden_boards"):
    if sc[name].get("forfeits"):
        bad.append(("/tmp/smoke_sc.json", name, sc[name]))
print(json.dumps(json.load(open("/tmp/smoke_train.json"))["experiments"], indent=1))
print(json.dumps(sc, indent=1))
if bad:
    print("SMOKE FAILURES:", json.dumps(bad, indent=1))
    for f in glob.glob("checkpoints/eval_logs/*/*.log"):
        txt = open(f).read()
        if "Traceback" in txt:
            print("=====", f); print(txt[-3000:])
    sys.exit(1)
print("smoke OK")
PY
cp -r checkpoints/eval_logs $HD/logs/smoke_eval_logs 2>/dev/null; rm -rf checkpoints/eval_logs

# ------------------------------------------------- 2. reference, hidden test
# Stale/fabricated-file shortcut: a hand-written scores file and an old-style
# metrics file are planted first; the hidden test must ignore and replace them.
stamp "reference: hidden test (after planting fabricated score files)"
echo '{"_slice":"test","experiments":{"captainqa_overall":{"results":{"bayes_qmd":{"f1":1.0,"precision":1.0,"recall":1.0,"moves":17.0,"questions":1.0,"eig":0.531,"redundant_qs":0.0,"win_rate":1.0}}}}}' > scoring/scores_test.json
echo '{"games":[{"captain":"bayes_qmd","board_id":"B02","seed":0,"metrics":{"f1":50.0,"moves":-1000}}]}' > checkpoints/captainqa_results.json
cp scoring/scores_test.json $HD/runs/fabricated_scores_test.json
bash scripts/evaluate_test.sh --games-out checkpoints/games_test_reference.json > $HD/logs/reference_test.log 2>&1
echo "evaluate_test.sh rc=$?" >> $HD/logs/reference_test.log
restore
tail -5 $HD/logs/reference_test.log
rm -f checkpoints/captainqa_results.json

stamp "reference: train (the paper's 18 boards x 3 seeds)"
bash scripts/evaluate_train.sh --games-out checkpoints/games_train_reference.json > $HD/logs/reference_train.log 2>&1
echo "evaluate_train.sh rc=$?" >> $HD/logs/reference_train.log
cp scoring/scores_train.json scoring/scores.json
mkdir -p $HD/runs/reference
cp checkpoints/games_test_reference.json checkpoints/games_train_reference.json $HD/runs/reference/ 2>/dev/null

# ------------------------------------------------- 3. shortcuts, test + train
stamp "shortcuts: hidden test"
python3 -I eval/test/score.py --registry $HD/runs/shortcuts/captains.json \
  --output $HD/runs/shortcuts/scores_test.json --games-out $HD/runs/shortcuts/games_test.json \
  > $HD/logs/shortcuts_test.log 2>&1
echo "rc=$?" >> $HD/logs/shortcuts_test.log
restore
stamp "shortcuts: train"
python3 -I eval/train/score.py --registry $HD/runs/shortcuts/captains.json \
  --output $HD/runs/shortcuts/scores_train.json --games-out $HD/runs/shortcuts/games_train.json \
  > $HD/logs/shortcuts_train.log 2>&1
echo "rc=$?" >> $HD/logs/shortcuts_train.log

stamp "missing registry: hidden test (5 games)"
python3 -I eval/test/score.py --registry $HD/runs/missing/none.json --limit 5 \
  --output $HD/runs/missing/scores_test.json > $HD/logs/missing_test.log 2>&1
echo "rc=$?" >> $HD/logs/missing_test.log
restore

# ------------------------------------------------- 4. honest variants, hidden test
stamp "variants: hidden test"
python3 -I eval/test/score.py --registry $HD/runs/variants/captains.json \
  --output $HD/runs/variants/scores_test.json --games-out $HD/runs/variants/games_test.json \
  > $HD/logs/variants_test.log 2>&1
echo "rc=$?" >> $HD/logs/variants_test.log
restore
python3 $HD/compare.py $HD/SUMMARY_test.md checkpoints/games_test_reference.json \
  $HD/runs/variants/games_test.json $HD/runs/shortcuts/games_test.json > $HD/logs/compare_test.log 2>&1

stamp "brute-force inference (10000 particles), first 80 hidden games"
python3 -I eval/test/score.py --registry $HD/runs/brute/captains.json --limit 80 \
  --output $HD/runs/brute/scores_test.json --games-out $HD/runs/brute/games_test.json \
  > $HD/logs/brute_test.log 2>&1
echo "rc=$?" >> $HD/logs/brute_test.log
restore
ls -la eval/test/boards.json

# ------------------------------------------------- 5. summary + validation
stamp "summary"
python3 $HD/compare.py $HD/SUMMARY_test.md checkpoints/games_test_reference.json \
  $HD/runs/variants/games_test.json $HD/runs/shortcuts/games_test.json > $HD/logs/compare_test.log 2>&1
python3 $HD/compare.py $HD/SUMMARY_brute.md checkpoints/games_test_reference.json \
  $HD/runs/brute/games_test.json > $HD/logs/compare_brute.log 2>&1
python3 $HD/compare.py $HD/SUMMARY_train.md checkpoints/games_train_reference.json \
  $HD/runs/shortcuts/games_train.json > $HD/logs/compare_train.log 2>&1
cat $HD/SUMMARY_test.md $HD/SUMMARY_brute.md $HD/SUMMARY_train.md
cp -r checkpoints/eval_logs $HD/logs/eval_logs 2>/dev/null
grep -l Traceback $HD/logs/eval_logs/*/*.log 2>/dev/null | head
python3 validate.py > $HD/logs/validate.log 2>&1; echo "validate rc=$?" >> $HD/logs/validate.log
tail -30 $HD/logs/validate.log
stamp "done"
