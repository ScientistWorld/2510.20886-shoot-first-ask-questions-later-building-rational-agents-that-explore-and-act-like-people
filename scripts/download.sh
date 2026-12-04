#!/bin/bash
# Fetch the public artifacts this gym was built from (run on a node with
# internet access). Nothing here is needed at evaluation time: the paper's 18
# CaptainQA boards are committed in eval/train/boards.json, and this script
# re-derives them from the official repository and checks that they match.
#
#   Official code + data: https://github.com/gabegrand/battleship
#   (paper: arXiv 2510.20886, "Shoot First, Ask Questions Later?")
set -euo pipefail
cd "$(dirname "$0")/.."

REPO_URL="https://github.com/gabegrand/battleship.git"
PINNED_COMMIT="b98a4ba1c55be1bd5aa8038d42ad0070c41cabcb"
DEST="data/downloads/battleship"

if [ ! -d "$DEST/.git" ]; then
  git clone --quiet "$REPO_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin || true
if git -C "$DEST" cat-file -e "${PINNED_COMMIT}^{commit}" 2>/dev/null; then
  git -C "$DEST" checkout --quiet "$PINNED_COMMIT"
else
  echo "Pinned commit $PINNED_COMMIT not found upstream; using the default branch."
fi
echo "Official repository at $DEST ($(git -C "$DEST" rev-parse --short HEAD))"

python3 - "$DEST" <<'PY'
import json, sys
from pathlib import Path
dest = Path(sys.argv[1]) / "experiments" / "collaborative" / "contexts"
sym = {"W": 0, "R": 1, "G": 2, "P": 3, "O": 4}
committed = json.loads(Path("eval/train/boards.json").read_text())["boards"]
for i in range(1, 19):
    bid = f"B{i:02d}"
    rows = [l.strip().split(",") for l in (dest / f"board_{bid}.txt").read_text().splitlines() if l.strip()]
    board = [[sym[s.strip()] for s in r] for r in rows]
    assert board == committed[bid], f"{bid} differs from eval/train/boards.json"
print("eval/train/boards.json matches the official B01-B18 boards.")
PY
echo "Download complete."
