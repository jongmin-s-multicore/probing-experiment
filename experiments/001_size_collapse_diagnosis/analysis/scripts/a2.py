"""Size-curve slopes across seeds and rollout steps."""
from __future__ import annotations

import json
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
GROUPS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        r = json.load(f)
    runs = r["runs"]
    seeds = list(runs)
    print("== (2) slopes")
    for key in ("recon", "tf1", "ol"):
        for k in ("3", "6", "12"):
            row = []
            for s in seeds:
                d = runs[s]["diagnose"]["size_curve"]["slope_model_vs_real_group_means"][f"{key}@k{k}"]
                flag = "X" if (d["hi"] < 1 or d["lo"] > 1) else "I"
                row.append(f"{d['slope']:.3f}[{d['lo']:.3f},{d['hi']:.3f}]{flag}")
            print(key, k, " | ".join(row))

    metrics = r["across_seeds"]["baseline_single"]["metrics"]
    slope_keys = [k for k in metrics if "slope" in k]
    print(len(slope_keys))
    print(slope_keys[:30])

    for s in seeds[:1]:
        for g in GROUPS:
            d = runs[s]["diagnose"]["size_curve"]["by_group"][g]
            summary = {k: {a: round(b, 0) for a, b in d[k].items()} for k in ("k3", "k6", "k12")}
            print(g, d["nominal_area_ratio"], d["measured_area_ratio_frame3_vs_ref"], summary)


if __name__ == "__main__":
    main()
