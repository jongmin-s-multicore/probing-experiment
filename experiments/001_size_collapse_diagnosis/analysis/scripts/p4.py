"""Heldout-size role breakdown and per-group bias summaries."""
from __future__ import annotations

import json
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]


def main() -> None:
    with open(EXP_DIR / "results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    seeds = list(runs)

    for typ in ("gt", "tf1", "ol"):
        for sub in ("role_extrap_small", "role_trained", "role_extrap_large"):
            row = []
            for s in seeds:
                d = runs[s]["probe"]["pools"]["mean"]["ridge"]["heldout_size"][typ][sub]
                row.append((d["r2_overall"]["mean"], d["slope_group_means"]["mean"], d["slope"]["mean"], d["n_episodes"]))
            print(typ, sub, [tuple((round(x, 3) if x is not None else None) for x in y) for y in row])

    for proto in ("heldout_size", "gt_transfer", "strat_cv"):
        for typ in ("gt", "tf1", "ol"):
            try:
                b = [runs[s]["probe"]["pools"]["mean"]["ridge"][proto][typ]["all"]["bias_log_area_by_group"] for s in seeds]
            except KeyError:
                continue
            groups = list(b[0])
            print(proto, typ, {g: [round(x[g], 2) for x in b] for g in groups})


if __name__ == "__main__":
    main()
