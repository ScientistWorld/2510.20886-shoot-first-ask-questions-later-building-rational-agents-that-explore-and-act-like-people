#!/bin/bash
# Install Python packages into the container.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.

set -e

echo "Installing Python dependencies..."
TARGET_DIR=/opt/paper_python

mkdir -p "$TARGET_DIR"

# Install only the runtime dependencies used by the faithful offline
# CaptainQA smoke-test path. Avoid legacy benchmark extras that are not used
# by `method/run_official_captain.py` and were causing overlay install errors.
python3 -m pip install \
    --target "$TARGET_DIR" \
    numpy \
    pandas \
    matplotlib \
    ipython \
    torch \
    transformers \
    accelerate \
    sentencepiece \
    python-dotenv \
    tqdm \
    2>&1 | tail -5

echo "Dependencies installed successfully."
PYTHONPATH="$TARGET_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import numpy, pandas, torch, transformers; print(f'numpy={numpy.__version__}, pandas={pandas.__version__}, torch={torch.__version__}, transformers={transformers.__version__}')"
