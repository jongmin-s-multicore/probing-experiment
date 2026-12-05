"""Open-loop/real ratios and across-seed t-tests on slopes (stdlib/numpy t distribution)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[2]
GROUPS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
T975_DF2 = 4.302652729911275


def _t_p_two_sided_df2(t_val: float) -> float:
    return 1.0 - abs(t_val) / math.sqrt(t_val * t_val + 2.0)


def _ttest_1samp_df2(x: np.ndarray, popmean: float = 0.0) -> tuple[float, float]:
    se = float(x.std(ddof=1)) / math.sqrt(len(x))
    t_val = float(x.mean() - popmean) / se
    return t_val, _t_p_two_sided_df2(t_val)


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    seeds = list(runs)
    print("k=12 ol/real ratio: mean-of-ratio (file), ratio-of-means, median per-episode; per seed")
    for g in GROUPS:
        mr = [runs[s]["diagnose"]["area"]["groups"][g]["last_frame"]["ratio_ol_over_real"]["mean"] for s in seeds]
        rm = [runs[s]["diagnose"]["area"]["groups"][g]["last_frame"]["ol"]["mean"] / runs[s]["diagnose"]["area"]["groups"][g]["last_frame"]["real"]["mean"] for s in seeds]
        md = [np.median(runs[s]["diagnose"]["area"]["groups"][g]["per_episode_ratio_ol_k12"]) for s in seeds]
        t1 = [runs[s]["diagnose"]["area"]["groups"][g]["last_frame"]["ratio_tf1_over_real"]["mean"] for s in seeds]
        print(g, "MoR", np.round(mr, 2), "RoM", np.round(rm, 2), "median", np.round(md, 2), "tf1 MoR", np.round(t1, 2), "seed sd RoM %.3f" % np.std(rm, ddof=1))

    def sl(key: str, k: int) -> list[float]:
        return [runs[s]["diagnose"]["size_curve"]["slope_model_vs_real_group_means"][f"{key}@k{k}"]["slope"] for s in seeds]

    for key in ("tf1", "ol", "recon"):
        for k in (3, 6, 12):
            x = np.array(sl(key, k))
            t_stat, p_val = _ttest_1samp_df2(x, 1.0)
            half = T975_DF2 * x.std(ddof=1) / math.sqrt(len(x))
            print(
                key, k,
                "mean %.3f sd %.3f" % (x.mean(), x.std(ddof=1)),
                "t=%.1f p=%.4f" % (t_stat, p_val),
                "seed-t 95%% CI [%.3f,%.3f]" % (x.mean() - half, x.mean() + half),
            )
    a, b = np.array(sl("tf1", 3)), np.array(sl("tf1", 12))
    print("tf1 k12-k3 paired", b - a, _ttest_1samp_df2(b - a, 0.0))

    for k in (3, 12):
        d = [runs[s]["diagnose"]["size_curve"]["slope_model_vs_real_group_means"][f"tf1@k{k}"] for s in seeds]
        print(k, "implied SE", [(x["hi"] - x["lo"]) / 3.92 for x in d])

    s0_curve = runs[seeds[0]]["diagnose"]["size_curve"]["by_group"]
    print("measured/nominal area ratio frame3 (s0):", [(g, round(s0_curve[g]["measured_area_ratio_frame3_vs_ref"], 3), s0_curve[g]["nominal_area_ratio"]) for g in GROUPS])
    print(runs[seeds[0]]["diagnose"]["label_check_particles_vs_mask_area"]["by_frame"])


if __name__ == "__main__":
    main()
