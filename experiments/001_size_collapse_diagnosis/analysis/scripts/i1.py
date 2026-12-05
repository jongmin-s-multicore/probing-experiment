"""Intervention 'remove' gain along u vs random directions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[2]
GROUPS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    print("remove: u gain | random: mean, median, max, n>1 | rank of u among 21 (1=largest) | emp p=(#rand>=u +1)/21 | decoded dlogarea u vs random frame0")
    for s, run_data in runs.items():
        for g in GROUPS:
            d = run_data["intervene"]["modes"]["remove"][g]
            u = d["tf_response_gain_along_u"]["mean"]
            rd = np.array(d["tf_response_gain_along_random_r"]["per_direction_mean"])
            p = (np.sum(rd >= u) + 1) / (len(rd) + 1)
            du = [x["mean"] for x in d["tf_decoded_dlogarea_u_by_frame"]]
            dr = d["tf_decoded_dlogarea_random_mean_by_frame"]
            print(
                f"{s[-2:]} {g} n={d['n_episodes']} u {u:.3f}[{d['tf_response_gain_along_u']['lo']:.3f},{d['tf_response_gain_along_u']['hi']:.3f}] "
                f"rand mean(file) {d['tf_response_gain_along_random_r']['mean']:.3f} recalcmean {rd.mean():.3f} med {np.median(rd):.3f} "
                f"p5-p95(file) {d['tf_response_gain_along_random_r']['p5']:.3f}-{d['tf_response_gain_along_random_r']['p95']:.3f} "
                f"max {rd.max():.2f} n>1: {(rd > 1).sum()} p={p:.3f} | dlog u {np.round(du, 3)} rand {np.round(dr, 4)}"
            )


if __name__ == "__main__":
    main()
