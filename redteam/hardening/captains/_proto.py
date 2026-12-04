"""Shared JSON-lines loop for the red-team Captains."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def serve(captain):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "quit":
            break
        if kind == "reset":
            captain.reset(msg)
            reply = {"ok": True}
        else:
            reply = captain.act(msg)
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
