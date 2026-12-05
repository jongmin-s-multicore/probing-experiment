"""Figure: D-IB raw by model (all pairs) and H-f gap per model. Reads analysis/recomputed_ib.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    with open(HERE / "recomputed_ib.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "all"]
    mods = ["ours", "random", "area", "oracle", "oracle_linear", "noninf"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, (m, t) in enumerate((("D-IB", "D-IB raw (all pairs)"), ("D-IB_area=", "D-IB_area= raw"), ("D-IB_area≠", "D-IB_area!= raw"))):
        for j, k in enumerate(mods):
            v = np.array([float(r["raw"]) for r in rows if r["metric"] == m and r["model"] == k])
            ax[i].scatter([j] * len(v), v, s=14)
            ax[i].errorbar(j, v.mean(), v.std(ddof=1), color="k", capsize=3)
        ax[i].set_xticks(range(len(mods)))
        ax[i].set_xticklabels(mods, rotation=30)
        ax[i].set_title(t)
    fig.tight_layout()
    fig.savefig(HERE / "fig_dib_raw_by_model.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
