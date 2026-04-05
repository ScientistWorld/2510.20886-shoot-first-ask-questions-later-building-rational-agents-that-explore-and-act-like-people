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

# Install core ML packages
uv pip install --system \
    numpy \
    torch \
    transformers \
    accelerate \
    sentencepiece \
    2>&1 | tail -5

echo "Dependencies installed successfully."
python3 -c "import numpy; import torch; import transformers; print(f'numpy={numpy.__version__}, torch={torch.__version__}')"
