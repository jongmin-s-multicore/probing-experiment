from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, DEFAULT_CACHE_MAIN, R


def main() -> None:
    D = DEFAULT_CACHE_MAIN
    with open(D / "data" / "episodes.json", encoding="utf-8") as f:
        eps = json.load(f)
    lvl = np.array([e["level"] for e in eps])[900:]
    yy = np.array([e["nominal_log_area"] for e in eps])[900:]
    role = np.array([e["role"] for e in eps])[900:]
    unseen = role != "trained"
    var_c = R["data_facts"]["common_label_variance_all_test_episodes"]
    in_pkl = Path(os.environ.get("EXP022_PREDS_PKL", str(HERE / "preds022.pkl")))
    with open(in_pkl, "rb") as f:
        preds = pickle.load(f)

    rng = np.random.RandomState(0)
    levidx = [np.where(lvl == l)[0] for l in R["axes"]["levels"]]
    draws = [np.concatenate([rng.choice(ix, len(ix)) for ix in levidx]) for _ in range(1000)]

    def boot(cond, kind, fn):
        def val(idx):
            return np.mean([fn(lambda mi, nn, k, s=s: preds[(cond, s, kind, mi, nn, k)], idx) for s in range(3)])
        full = np.arange(900)
        pt = val(full)
        bs = np.array([val(d) for d in draws[:300]])
        return pt, np.percentile(bs, [2.5, 97.5])

    def r2un(idx, h):
        m = unseen[idx]
        i = idx[m]
        y = yy[i]
        return 1 - ((y - h[i]) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    print("== episode-bootstrap (300 draws, stratified by level) 95% interval of the 3-seed mean (eval-episode sampling noise only)")
    rows = []
    for cond in CONDS:
        for kind in ("retrained", "fixed_ruler"):
            for name, fn in (
                ("OL out step12", lambda g, i: r2un(i, g(0, "out", 11))),
                ("TF out step12", lambda g, i: r2un(i, g(1, "out", 11))),
                ("OL-TF out step12", lambda g, i: r2un(i, g(0, "out", 11)) - r2un(i, g(1, "out", 11))),
                ("OL-TF out step6", lambda g, i: r2un(i, g(0, "out", 5)) - r2un(i, g(1, "out", 5))),
                ("OL out-h0 step6", lambda g, i: r2un(i, g(0, "out", 5)) - r2un(i, g(0, "h0", 5))),
                ("TF out-h0 step6", lambda g, i: r2un(i, g(1, "out", 5)) - r2un(i, g(1, "h0", 5))),
                ("TF out-h0 step2", lambda g, i: r2un(i, g(1, "out", 1)) - r2un(i, g(1, "h0", 1))),
                ("RST-OL out step12", lambda g, i: r2un(i, g(2, "out", 11)) - r2un(i, g(0, "out", 11))),
                ("TF step12-step1 out", lambda g, i: r2un(i, g(1, "out", 11)) - r2un(i, g(1, "out", 0))),
            ):
                pt, ci = boot(cond, kind, fn)
                print(f"{cond} {kind} {name}: {pt:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]")
                rows.append((cond, kind, name, float(pt), float(ci[0]), float(ci[1])))
    with open(HERE / "bootstrap_cells.json", "w", encoding="utf-8") as f:
        json.dump(rows, f)
    groups = {
        "trained(a060,ind,a160)": ["a060", "ind", "a160"],
        "interp(a080,a125)": ["a080", "a125"],
        "extrap_low(a026,a040)": ["a026", "a040"],
        "extrap_high(a200,a248)": ["a200", "a248"],
    }
    print("== per level-group MSE / common label variance (seed mean), out node, retrained | fixed_ruler")
    for cond in CONDS:
        for kind in ("retrained", "fixed_ruler"):
            for mn, mi in (("TF", 1), ("OL", 0)):
                for k in (0, 5, 11):
                    o = []
                    for _g, ls in groups.items():
                        m = np.isin(lvl, ls)
                        o.append(np.mean([(((preds[(cond, s, kind, mi, "out", k)] - yy) ** 2)[m].mean()) / var_c for s in range(3)]))
                    print(cond, kind, mn, "step", k + 1, " ".join(f'{g.split("(")[0]}={v:.3f}' for g, v in zip(groups, o)))


if __name__ == "__main__":
    main()
