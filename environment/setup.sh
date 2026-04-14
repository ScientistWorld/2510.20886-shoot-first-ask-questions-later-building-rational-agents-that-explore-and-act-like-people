#!/bin/bash
# No overlay package install is required for the standalone SMC reproduction.
#
# NumPy is installed in environment/container.def via Ubuntu's python3-numpy
# package. Earlier pip/uv overlay installs timed out in the scheduler setup
# phase, so keep this script to a fast sanity check.

set -euo pipefail

echo "Checking Python dependencies..."
python3 -c "import numpy; print(f'numpy={numpy.__version__}')"
echo "Dependency check complete."
