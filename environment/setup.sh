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
# Keep the default install lean enough for the scheduler setup timeout: the
# standalone SMC reproduction only needs NumPy, while the vendored official
# repo's non-HF imports use pandas/dotenv/openai/rich. The local HF LLM stack is
# optional because Torch/Transformers downloads can exceed the setup time limit.
UV_LINK_MODE=copy uv pip install \
    --python /usr/bin/python3 \
    --target "$TARGET_DIR" \
    numpy==1.26.4 \
    pandas==2.1.4 \
    python-dotenv==1.0.1 \
    openai==1.77.0 \
    rich==14.0.0

if [ "${INSTALL_LLM_EXTRAS:-0}" = "1" ]; then
    echo "Installing optional local-HF LLM dependencies..."
    UV_LINK_MODE=copy uv pip install \
        --python /usr/bin/python3 \
        --target "$TARGET_DIR" \
        torch==2.1.2 \
        transformers==4.43.1 \
        accelerate==0.33.0 \
        sentencepiece==0.2.0
fi

echo "Dependencies installed successfully."
PYTHONPATH="$TARGET_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import numpy, pandas, openai, rich; print(f'numpy={numpy.__version__}, pandas={pandas.__version__}, openai={openai.__version__}')"
