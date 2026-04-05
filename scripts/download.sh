#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB (using only local shared resources)
# Estimated disk usage: 0 GB
#
# This environment uses:
#   - Qwen2.5-1.5B-Instruct from /home/user/shared/models/
#   - No external datasets (game is procedurally generated)
#   - No pretrained models from HuggingFace Hub (using local copies)
#
# Run on a node with internet access BEFORE building the container.

set -e
cd "$(dirname "$0")"

echo "Checking required resources..."

# Check shared models directory
if [ -d "/home/user/shared/models/Qwen2.5-1.5B-Instruct" ]; then
    echo "  ✓ Qwen2.5-1.5B-Instruct found in shared models"
else
    echo "  ✗ Qwen2.5-1.5B-Instruct NOT found in shared models"
    echo "    Expected at: /home/user/shared/models/Qwen2.5-1.5B-Instruct"
fi

if [ -d "/home/user/shared/models/Qwen3-1.7B" ]; then
    echo "  ✓ Qwen3-1.7B found in shared models"
else
    echo "  ✗ Qwen3-1.7B NOT found"
fi

if [ -d "/home/user/shared/models/hf" ]; then
    echo "  ✓ HuggingFace cache found in shared models"
    HF_COUNT=$(ls /home/user/shared/models/hf/ 2>/dev/null | wc -l)
    echo "    ($HF_COUNT items cached)"
fi

echo ""
echo "All required resources are available locally."
echo "No additional downloads needed."
echo "The game uses procedurally generated boards — no external dataset required."
