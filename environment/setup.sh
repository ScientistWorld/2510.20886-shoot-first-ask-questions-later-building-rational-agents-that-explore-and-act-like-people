#!/bin/bash
# Install Python packages into a writable overlay path inside the container.
#
# The cluster overlay rejects writes into the default system site-packages path,
# so we install the runtime dependencies into /opt/paper_python and export that
# directory from the runtime shell scripts.

set -euo pipefail

echo "Installing Python dependencies..."
TARGET_DIR=/opt/paper_python

mkdir -p "$TARGET_DIR"
rm -rf "${TARGET_DIR:?}/"*

# Use uv for fast dependency resolution while avoiding writes into /usr/local.
# Copy mode avoids filesystem-specific linking issues on the cluster overlay.
UV_LINK_MODE=copy uv pip install \
    --python /usr/bin/python3 \
    --target "$TARGET_DIR" \
    numpy==1.26.4 \
    pandas==2.1.4 \
    matplotlib==3.8.4 \
    ipython==8.30.0 \
    torch==2.1.2 \
    transformers==4.43.1 \
    accelerate==0.33.0 \
    sentencepiece==0.2.0 \
    python-dotenv==1.0.1 \
    tqdm==4.66.5 \
    scipy==1.11.4 \
    lark==1.1.9 \
    nltk==3.8.1 \
    openai==1.77.0 \
    scikit-learn==1.6.1 \
    rich==14.0.0

echo "Dependencies installed successfully."
PYTHONPATH="$TARGET_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import numpy, pandas, torch, transformers, scipy, lark, openai; print(f'numpy={numpy.__version__}, pandas={pandas.__version__}, torch={torch.__version__}, transformers={transformers.__version__}, scipy={scipy.__version__}')"
