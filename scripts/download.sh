#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB if shared Qwen models are already cached.
# Estimated disk usage: 0 GB in this workspace.
#
# This environment uses:
#   - Preferred runtime default: Qwen2.5-1.5B-Instruct from /home/user/shared/models/
#   - Optional alternative: Qwen3-1.7B from /home/user/shared/models/
#   - The official Battleship boards vendored in method/official_repo
#
# Run on a node with internet access BEFORE building the container.

set -e
cd "$(dirname "$0")"

echo "Checking required local resources..."

# Check shared models directory
if [ -d "/home/user/shared/models/Qwen2.5-1.5B-Instruct" ]; then
    echo "  ✓ Preferred runtime default Qwen2.5-1.5B-Instruct found in shared models"
else
    echo "  ✗ Preferred runtime default Qwen2.5-1.5B-Instruct NOT found in shared models"
    echo "    Expected at: /home/user/shared/models/Qwen2.5-1.5B-Instruct"
fi

if [ -d "/home/user/shared/models/Qwen3-1.7B" ]; then
    echo "  ✓ Optional alternative Qwen3-1.7B found in shared models"
else
    echo "  ! Optional alternative Qwen3-1.7B NOT found"
fi

if [ -d "/home/user/shared/models/hf" ]; then
    echo "  ✓ HuggingFace cache found in shared models"
    HF_COUNT=$(ls /home/user/shared/models/hf/ 2>/dev/null | wc -l)
    echo "    ($HF_COUNT items cached)"
fi

echo ""
echo "If a required model is missing, pre-download it into /home/user/shared/models before submitting."
