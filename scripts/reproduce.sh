#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This script runs the full reproduction pipeline.

set -e
cd /home/user

echo "===== Full Reproduction Pipeline ====="
echo "Started at: $(date)"

# Run baselines first
echo ""
echo "=== Running baselines ==="
bash scripts/baseline.sh

# Run paper's method
echo ""
echo "=== Running paper's method ==="
bash scripts/method.sh

# Validate
echo ""
echo "=== Validating results ==="
python3 validate.py --compare

echo ""
echo "===== Reproduction Complete ====="
echo "Finished at: $(date)"
