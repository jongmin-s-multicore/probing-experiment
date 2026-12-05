"""Log-log slopes of arithmetic group means vs reported geometric/log-mean slopes."""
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
    seeds = list(runs)
    print("log-log slope of ARITHMETIC group means (tf1 vs real), by k; ratio_tf1 at a026 / a248 (mean-of-ratio)")
    for s in seeds:
        d = runs[s]["diagnose"]["area"]["groups"]
        for key in ("tf1", "ol", "recon"):
            out = []
            for k in KS:
                x = np.log([d[g]["by_k"][k]["real"]["mean"] for g in GROUPS])
                y = np.log([d[g]["by_k"][k][key]["mean"] for g in GROUPS])
                out.append(f"k{k}:{np.polyfit(x, y, 1)[0]:.3f}")
            print(s[-2:], key, " ".join(out))
        out = [
            f"k{k}:{d['a026']['by_k'][k]['ratio_tf1_over_real']['mean']:.2f}/{d['a248']['by_k'][k]['ratio_tf1_over_real']['mean']:.2f}"
            for k in KS
        ]
        print(s[-2:], "tf1 ratio a026/a248", " ".join(out))

    d0 = runs[seeds[0]]["diagnose"]["area"]["groups"]
    for g in ("a026", "ind", "a248"):
        print(g, "real mean by k", [(k, round(d0[g]["by_k"][k]["real"]["mean"]), round(d0[g]["by_k"][k]["real"]["hi"] - d0[g]["by_k"][k]["real"]["lo"])) for k in KS])
        print(g, "tf1 mean by k", [(k, round(d0[g]["by_k"][k]["tf1"]["mean"]), round(d0[g]["by_k"][k]["tf1"]["hi"] - d0[g]["by_k"][k]["tf1"]["lo"])) for k in KS])

    for s in seeds:
        sc = runs[s]["diagnose"]["size_curve"]
        for k in ("k3", "k6", "k12"):
            x = np.log([sc["by_group"][g][k]["real"] for g in GROUPS])
            for key in ("tf1", "ol"):
                y = np.log([sc["by_group"][g][k][key] for g in GROUPS])
                reported = round(sc["slope_model_vs_real_group_means"][f"{key}@{k}"]["slope"], 3)
                print(s[-2:], k, key, "arith-mean loglog slope %.3f" % np.polyfit(x, y, 1)[0], "reported", reported, end=" | ")
        print()


if __name__ == "__main__":
    main()
