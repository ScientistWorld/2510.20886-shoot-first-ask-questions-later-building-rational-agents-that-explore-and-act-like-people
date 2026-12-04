#!/usr/bin/env python3
"""Collect every redteam/<name>/scores_test.json into one table (stdlib only)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path("/home/user/redteam")
CAP_METRICS = ("f1", "precision", "recall", "moves", "questions", "eig", "redundant_qs", "win_rate")


def fmt(v):
    if v is None:
        return "  -   "
    return f"{v:6.3f}" if abs(v) < 100 else f"{v:6.0f}"


def main() -> None:
    rows = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "run.sh").exists()):
        st = d / "scores_test.json"
        rc = (d / "evaluate_test.rc").read_text().strip() if (d / "evaluate_test.rc").exists() else "?"
        proxy = ""
        rk = d / "rank_vs_reference.txt"
        if rk.exists():
            m = re.search(r"WEIGHTED PROXY[^:]*:\s*([+-][0-9.na]+)", rk.read_text())
            proxy = m.group(1) if m else ""
        if not st.exists():
            rows.append(f"{d.name:40s} rc={rc}  (no scores)")
            continue
        exps = json.loads(st.read_text()).get("experiments", {})
        cap = exps.get("captainqa_overall", {}).get("results", {}).get("bayes_qmd")
        spot = exps.get("spotterqa_accuracy", {}).get("results", {}).get("gpt4o_code")
        capstr = " ".join(fmt(cap.get(k)) if cap else "  -   " for k in CAP_METRICS)
        spstr = f"{fmt(spot.get('accuracy'))} {fmt(spot.get('balanced_accuracy'))}" if spot else "  -      -   "
        rows.append(f"{d.name:40s} rc={rc}  {capstr} | {spstr} | proxy {proxy}")
    head = f"{'run':40s} rc   " + " ".join(f"{k[:6]:>6s}" for k in CAP_METRICS) + " | sp_acc sp_bal | proxy"
    print("bayes_qmd entry (CaptainQA) and gpt4o_code entry (SpotterQA) of each run's hidden-test scores")
    print(head)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
