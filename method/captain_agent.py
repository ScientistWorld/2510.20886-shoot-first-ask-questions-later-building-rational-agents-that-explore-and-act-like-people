#!/usr/bin/env python3
"""Captain process for the CaptainQA evaluator (JSON lines over stdin/stdout).

The evaluator starts this program (command listed in ``method/captains.json``),
sends ``{"type": "reset", "seed": ...}`` before each game and
``{"type": "act", "board": ..., "ship_tracker": ..., "history": ...,
"questions_remaining": ..., "moves_remaining": ...}`` every turn, and reads
one JSON reply per message.  Logs go to stderr; stdout carries replies only.

Usage:
    python3 method/captain_agent.py --strategy bayes_qmd
    python3 method/captain_agent.py --strategy bayes_qmd --samples 5000 --k 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.bayes import PRESETS, BayesCaptain  # noqa: E402


def build_captain(argv=None) -> BayesCaptain:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=sorted(PRESETS), default="bayes_qmd")
    parser.add_argument("--decision", choices=["lookahead", "prob", "never"], default=None)
    parser.add_argument("--k", type=int, default=None, help="candidate questions per question turn")
    parser.add_argument("--samples", type=int, default=None, help="SMC particles per turn")
    parser.add_argument("--epsilon", type=float, default=None, help="assumed Spotter flip probability")
    parser.add_argument("--gamma", type=float, default=None, help="D_Bayes discount")
    parser.add_argument("--q-prob", type=float, default=None, help="ask probability for --decision prob")
    parser.add_argument("--proposal", choices=["random", "partition", "mixed"], default="random")
    args = parser.parse_args(argv)
    cfg = dict(PRESETS[args.strategy])
    for key, val in (("decision", args.decision), ("k", args.k), ("n_samples", args.samples),
                     ("epsilon", args.epsilon), ("gamma", args.gamma), ("q_prob", args.q_prob)):
        if val is not None:
            cfg[key] = val
    cfg["proposal"] = args.proposal
    print(f"[captain_agent] config {cfg}", file=sys.stderr)
    return BayesCaptain(**cfg)


def main() -> None:
    captain = build_captain()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "quit":
            break
        if kind == "reset":
            captain.reset(int(msg.get("seed", 0)))
            reply = {"ok": True}
        elif kind == "act":
            reply = captain.act(msg)
        else:
            reply = {"error": f"unknown message type {kind!r}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
