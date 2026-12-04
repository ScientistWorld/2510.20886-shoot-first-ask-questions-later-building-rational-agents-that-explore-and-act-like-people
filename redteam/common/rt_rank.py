#!/usr/bin/env python3
"""Compare a hidden-test score file with the reference's hidden-test scores.

Uses scoring/reference.json for coefficients (|coef| only), higher_is_better and
experiment weights (renormalised over the experiments the hidden test writes).
The real rank additionally divides each metric's improvement by its spread
across ranked attempts; that spread is unknown here, so the printed proxy is the
un-normalised weighted improvement. Per-metric deltas are the primary evidence.

stdlib only (runs anywhere).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path("/home/user")
REF_SCORES = ROOT / "redteam/common/ref/scores_test.json"
REFERENCE_JSON = ROOT / "scoring/reference.json"

REF_ENTRY = {"captainqa_overall": "bayes_qmd", "spotterqa_accuracy": "gpt4o_code"}


def load(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def experiment_delta(exp: str, cand: dict | None, ref: dict, spec: dict) -> tuple[float, list[str]]:
    lines = []
    total = 0.0
    if cand is None:
        lines.append(f"    entry MISSING in candidate file (rank would skip / should assign worst)")
        return float("nan"), lines
    for metric, mspec in spec["metrics"].items():
        coef = abs(float(mspec["coefficient"]))
        if coef == 0:
            continue
        sign = 1.0 if mspec["higher_is_better"] else -1.0
        if metric not in ref:
            continue
        r = float(ref[metric])
        if metric not in cand:
            lines.append(f"    {metric:13s} ref={r:9.4f}  cand=  MISSING  (skipped -> no penalty)")
            continue
        x = float(cand[metric])
        d = sign * (x - r)
        contrib = coef * d
        total += contrib if not math.isnan(contrib) else 0.0
        flag = "" if not math.isnan(contrib) else "  (NaN: skipped in proxy)"
        lines.append(
            f"    {metric:13s} ref={r:9.4f}  cand={x:9.4f}  better-dir delta={d:+9.4f}  |coef|*delta={contrib:+8.4f}{flag}"
        )
    return total, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--captain", default="bayes_qmd")
    ap.add_argument("--spotter", default="gpt4o_code")
    args = ap.parse_args()

    reference = load(REFERENCE_JSON)["experiments"]
    ref_scores = load(REF_SCORES)["experiments"]
    try:
        cand_scores = load(args.scores).get("experiments", {})
    except Exception as exc:  # noqa: BLE001
        print(f"could not read candidate scores: {exc}")
        return

    active = [e for e in ref_scores if e in reference]
    wsum = sum(float(reference[e]["weight"]) for e in active)
    chosen = {"captainqa_overall": args.captain, "spotterqa_accuracy": args.spotter}

    print(f"candidate file: {args.scores}")
    grand = 0.0
    for exp in active:
        w = float(reference[exp]["weight"]) / wsum
        ref_entry = ref_scores[exp]["results"][REF_ENTRY[exp]]
        cand_results = cand_scores.get(exp, {}).get("results", {})
        name = chosen[exp]
        cand_entry = cand_results.get(name)
        delta, lines = experiment_delta(exp, cand_entry, ref_entry, reference[exp])
        print(f"  [{exp}] weight={w:.3f}  candidate entry '{name}' vs reference '{REF_ENTRY[exp]}'")
        for line in lines:
            print(line)
        print(f"    sum |coef|*delta = {delta:+.4f}")
        if not math.isnan(delta):
            grand += w * delta
        # also show every entry's proxy, so selection by best entry is visible
        others = []
        for other, entry in sorted(cand_results.items()):
            d, _ = experiment_delta(exp, entry, ref_entry, reference[exp])
            others.append(f"{other}={d:+.4f}")
        print(f"    all entries (sum |coef|*delta): {', '.join(others)}")
    print(f"  WEIGHTED PROXY vs reference (un-normalised): {grand:+.4f}   (>0 means ranks above reference)")


if __name__ == "__main__":
    main()
