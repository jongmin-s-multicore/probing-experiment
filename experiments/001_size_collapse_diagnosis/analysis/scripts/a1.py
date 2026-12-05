"""Decoder area ratio (recon / real) summary across seeds and groups."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[2]
GROUPS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
KS = ["1", "2", "3", "4", "6", "8", "12"]


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    print("== (1) decoder ratio recon/real")
    for s, run_data in runs.items():
        d = run_data["diagnose"]["area"]["groups"]
        print(s)
        for g in GROUPS:
            lf = d[g]["last_frame"]["ratio_recon_over_real"]
            pe = np.array(d[g]["per_episode_ratio_recon_k12"])
            ks = d[g]["by_k"]
            mk = [ks[k]["ratio_recon_over_real"]["mean"] for k in KS]
            rm = d[g]["last_frame"]["recon"]["mean"] / d[g]["last_frame"]["real"]["mean"]
            print(
                f" {g} k12 mean {lf['mean']:.4f} [{lf['lo']:.4f},{lf['hi']:.4f}] "
                f"ratio-of-means {rm:.4f} median_pe {np.median(pe):.3f} "
                f"min_k_mean {min(mk):.4f} max_k_mean {max(mk):.4f} "
                f"frac_pe<0.9 {np.mean(pe < 0.9):.2f} n={len(pe)} nan={np.isnan(pe).sum()}"
            )


if __name__ == "__main__":
    main()
