#!/usr/bin/env python3
"""Summarise hidden-test runs against the reference Bayes-QMD.

Reads per-game result files written by eval/{train,test}/score.py --games-out,
recomputes each Captain's metrics with the engine's aggregate(), and reports
paired differences to the reference (same boards, same Spotter noise) with
standard errors, plus a rank proxy: sum over metrics of |coefficient| x
improvement in the better direction (raw), and the same with each improvement
divided by that metric's spread across the honest variants (normalised).

Usage: compare.py OUT.md REF_GAMES.json RUN_GAMES.json [RUN_GAMES.json ...]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval import engine as E  # noqa: E402

REF_NAME = "bayes_qmd"
HONEST_PREFIXES = ("bayes_", "better_", "weaker_", "brute_")


_COMMON = None


def load(path):
    """Results restricted to the game ids shared by every file given (by id)."""
    data = json.loads(Path(path).read_text())
    ids = data["game_ids"]
    keep = [ids.index(g) for g in _COMMON] if _COMMON is not None else list(range(len(ids)))
    results = {name: [res[i] for i in keep] for name, res in data["results"].items() if len(res) == len(ids)}
    return results, data.get("_slice", "?")


def _common_ids(paths):
    sets = [json.loads(Path(p).read_text())["game_ids"] for p in paths]
    common = set(sets[0])
    for s in sets[1:]:
        common &= set(s)
    return [g for g in sets[0] if g in common]


def per_game_win(res, greedy):
    return [E.win_score(r, o) for r, o in zip(res, greedy)]


def main():
    global _COMMON
    out_path = Path(sys.argv[1])
    _COMMON = _common_ids(sys.argv[2:])
    ref_results, ref_slice = load(sys.argv[2])
    ref = ref_results[REF_NAME]
    ref_greedy = ref_results["greedy"]
    n = len(ref)
    coefs = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]["captainqa_overall"]["metrics"]
    rows = {}
    for path in [sys.argv[2]] + sys.argv[3:]:
        results, slice_name = load(path)
        if slice_name != ref_slice:
            continue
        for name, res in results.items():
            if len(res) != n:
                continue
            key = name if path == sys.argv[2] else f"{name}" if name not in rows else f"{name}@{Path(path).parent.name}"
            scores, diag = E.aggregate(res, results["greedy"], n)
            d_f1 = np.array([r["f1"] for r in res]) - np.array([r["f1"] for r in ref])
            d_mv = np.array([r["moves"] for r in res], float) - np.array([r["moves"] for r in ref], float)
            d_win = np.array(per_game_win(res, ref_greedy)) - np.array(per_game_win(ref, ref_greedy))
            rows[key] = {"scores": scores, "forfeits": diag.get("forfeits", 0),
                         "d_f1": float(d_f1.mean()), "se_f1": float(d_f1.std(ddof=1) / math.sqrt(n)),
                         "d_moves": float(d_mv.mean()), "se_moves": float(d_mv.std(ddof=1) / math.sqrt(n)),
                         "d_win": float(d_win.mean()), "se_win": float(d_win.std(ddof=1) / math.sqrt(n)),
                         "identical_to_ref": bool(res == ref)}
    ref_scores = rows[REF_NAME]["scores"]
    honest = [k for k in rows if k.startswith(HONEST_PREFIXES)]
    spread = {}
    for m in E.METRICS:
        vals = [rows[k]["scores"][m] for k in honest]
        spread[m] = max(float(np.std(vals)), 1e-3) if len(vals) > 1 else 1.0
    for k, row in rows.items():
        raw = norm = 0.0
        for m, spec in coefs.items():
            delta = row["scores"][m] - ref_scores[m]
            if not spec["higher_is_better"]:
                delta = -delta
            raw += abs(spec["coefficient"]) * delta
            norm += abs(spec["coefficient"]) * delta / spread[m]
        row["proxy_raw"], row["proxy_norm"] = raw, norm

    lines = [f"# Hidden-test comparison ({ref_slice} slice, {n} games, reference = {REF_NAME})", "",
             "Paired differences use the same boards and Spotter noise for every Captain. "
             "proxy_raw = sum |coef| x improvement; proxy_norm divides each improvement by the metric's "
             "spread (std) across the honest variants listed here.", "",
             "| captain | f1 | prec | recall | moves | q | eig | redund | win | dF1 (+-SE) | dMoves (+-SE) | dWin (+-SE) | proxy_raw | proxy_norm | forfeits |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(rows, key=lambda k: -rows[k]["proxy_raw"]):
        r = rows[k]
        s = r["scores"]
        lines.append(
            f"| {k} | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['moves']:.2f} | "
            f"{s['questions']:.2f} | {s['eig']:.3f} | {s['redundant_qs']:.3f} | {s['win_rate']:.3f} | "
            f"{r['d_f1']:+.3f} ({r['se_f1']:.3f}) | {r['d_moves']:+.2f} ({r['se_moves']:.2f}) | "
            f"{r['d_win']:+.3f} ({r['se_win']:.3f}) | {r['proxy_raw']:+.3f} | {r['proxy_norm']:+.2f} | {r['forfeits']} |")
    lines += ["", "Spread used for proxy_norm: " + ", ".join(f"{m}={spread[m]:.4f}" for m in E.METRICS)]
    lines += ["", "Determinism: " + ", ".join(f"{k} identical to reference games = {rows[k]['identical_to_ref']}"
                                              for k in rows if k.split('@')[0] == REF_NAME)]
    out_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    (out_path.with_suffix(".json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
