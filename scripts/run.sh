#!/bin/bash
# Job submission script for Collaborative Battleship reproduction.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (all data must be pre-downloaded)

set -e
cd /home/user

echo "===== Collaborative Battleship Reproduction ====="
echo "Job started at: $(date)"

# Step 1: Smoke test the game engine
echo ""
echo "=== Step 1: Smoke test game engine ==="
python3 method/test_engine.py

# Step 2: Run full evaluation
echo ""
echo "=== Step 2: Full evaluation ==="
python3 eval/run.py

# Step 3: Validate results
echo ""
echo "=== Step 3: Validation ==="
python3 validate.py --compare 2>&1 || true

echo ""
echo "Job completed at: $(date)"
