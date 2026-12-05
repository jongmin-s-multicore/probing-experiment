"""Robust intervention summaries (u vs median random direction, decoded area shifts, set modes)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[2]
GROUPS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]


def _wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    try:
        from scipy import stats
        res = stats.wilcoxon(x, y)
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        d = np.asarray(x, float) - np.asarray(y, float)
        d = d[d != 0]
        n = len(d)
        abs_d = np.abs(d)
        order = np.argsort(abs_d, kind="mergesort")
        ranks = np.empty(n, float)
        sa = abs_d[order]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sa[j + 1] == sa[i]:
                j += 1
            ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        w_pos = float(ranks[d > 0].sum())
        w_neg = float(ranks[d < 0].sum())
        stat = min(w_pos, w_neg)
        mu = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (stat - mu) / sd if sd > 0 else 0.0
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return stat, p


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    seeds = list(runs)

    for s in seeds:
        for g in ("a125", "a080", "ind"):
            rd = np.array(runs[s]["intervene"]["modes"]["remove"][g]["tf_response_gain_along_random_r"]["per_direction_mean"])
            print(s[-2:], g, "argmax", rd.argmax(), round(rd.max(), 2), "second", np.sort(rd)[-2].round(3), "top3 idx", np.argsort(rd)[-3:])

    for s in seeds:
        u = [runs[s]["intervene"]["modes"]["remove"][g]["tf_response_gain_along_u"]["mean"] for g in GROUPS]
        m = [np.median(runs[s]["intervene"]["modes"]["remove"][g]["tf_response_gain_along_random_r"]["per_direction_mean"]) for g in GROUPS]
        u_arr, m_arr = np.array(u), np.array(m)
        print(s[-2:], "u-median(rand) per group", np.round(u_arr - m_arr, 3), "ratio u/median", np.round(u_arr / m_arr, 2))

    allu, allm = [], []
    for s in seeds:
        for g in GROUPS:
            d = runs[s]["intervene"]["modes"]["remove"][g]
            rd = np.array(d["tf_response_gain_along_random_r"]["per_direction_mean"])
            allu.append(d["tf_response_gain_along_u"]["mean"])
            allm.append(float(np.median(rd)))
    print("wilcoxon 27 pairs (non-independent):", _wilcoxon_signed_rank(np.array(allu), np.array(allm)))

    for s in seeds:
        du = np.array([[x["mean"] for x in runs[s]["intervene"]["modes"]["remove"][g]["tf_decoded_dlogarea_u_by_frame"]] for g in GROUPS])
        dc = np.array([[x["lo"] > 0 or x["hi"] < 0 for x in runs[s]["intervene"]["modes"]["remove"][g]["tf_decoded_dlogarea_u_by_frame"]] for g in GROUPS])
        print(s[-2:], "dlogarea_u mean by frame over groups", du.mean(0).round(4), "groups with CI excl 0 per frame", dc.sum(0))
        dr = np.array([runs[s]["intervene"]["modes"]["remove"][g]["tf_decoded_dlogarea_random_mean_by_frame"] for g in GROUPS])
        print("   random", dr.mean(0).round(4))

    for s in seeds[:1]:
        for g in ("a026", "ind", "a248"):
            d = runs[s]["intervene"]["modes"]["remove"][g]
            print(g, "ol dlog by k", np.round(d["ol_decoded_dlogarea_by_k"], 3))

    print()
    for mode in runs[seeds[0]]["intervene"]["modes"]:
        if mode == "remove":
            continue
        for s in seeds:
            g = list(runs[s]["intervene"]["modes"][mode])[0]
            d = runs[s]["intervene"]["modes"][mode][g]
            rd = np.array(d["tf_response_gain_along_random_r"]["per_direction_mean"])
            print(
                mode, s[-2:],
                f"u gain {d['tf_response_gain_along_u']['mean']:.3f}[{d['tf_response_gain_along_u']['lo']:.3f},{d['tf_response_gain_along_u']['hi']:.3f}] "
                f"rand med {np.median(rd):.3f} mean {rd.mean():.3f} min {rd.min():.2f} max {rd.max():.2f}  "
                f"dlog u {np.round([x['mean'] for x in d['tf_decoded_dlogarea_u_by_frame']], 3)} "
                f"rand {np.round(d['tf_decoded_dlogarea_random_mean_by_frame'], 3)} OL final dlog {d['ol_decoded_dlogarea_by_k'][-1]:.3f}",
            )


if __name__ == "__main__":
    main()
