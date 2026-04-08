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

# Install runtime dependencies for the official Battleship implementation and
# the local Hugging Face backend used in place of OpenRouter.
uv pip install --system \
    numpy \
    pandas \
    matplotlib \
    ipython \
    torch \
    transformers \
    accelerate \
    sentencepiece \
    python-dotenv \
    rich \
    tqdm \
    scipy \
    openai \
    2>&1 | tail -5

echo "Dependencies installed successfully."
python3 -c "import numpy, pandas, torch, transformers; print(f'numpy={numpy.__version__}, pandas={pandas.__version__}, torch={torch.__version__}, transformers={transformers.__version__}')"
