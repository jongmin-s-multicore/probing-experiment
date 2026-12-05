from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, R, arr


def main() -> None:
    np.set_printoptions(precision=3, suppress=True, linewidth=220)
    OL, TF = 0, 1
    yt = np.array(R["axes"]["level_true_log_area"])
    tr = [2, 4, 6]
    un = [0, 1, 3, 5, 7, 8]

    def lm(probe, cond, mi, k, ni):
        return np.array([R["cells"][probe][f"exp002_{cond}_s{s}"]["level_mean_pred"] for s in range(3)], float)[:, mi, k, ni, :]

    def cal(m, idx):
        x = yt[idx]
        out = []
        for s in range(3):
            sl, ic = np.polyfit(x, m[s, idx], 1)
            out.append((sl, ic, np.corrcoef(x, m[s, idx])[0, 1], np.mean(m[s, idx] - x)))
        return np.array(out).mean(0), np.array(out).std(0, ddof=1)

    print("true", np.round(yt, 3))
    for cond in CONDS:
        print("=====", cond)
        for mi, mn in ((TF, "TF"), (OL, "OL")):
            for k in (0, 5, 11):
                for probe, ni in (("retrained", 7), ("fixed_ruler", 7), ("transfer", 0)):
                    m = lm(probe, cond, mi, k, ni)
                    c, cs = cal(m, un)
                    c2, _ = cal(m, tr)
                    r2u = arr(probe, cond, "r2_unseen")[:, mi, k, ni if probe != "transfer" else 0].mean()
                    print(f"{mn} step{k + 1:2d} {probe:11s} R2u {r2u:.3f} | unseen levels: slope {c[0]:.2f}+-{cs[0]:.2f} int {c[1]:+.2f} corr {c[2]:.3f} bias {c[3]:+.3f} | trained levels slope {c2[0]:.2f} corr {c2[2]:.3f}")
                    if k in (0, 11) and mi == OL and probe != "fixed_ruler":
                        print("     mean pred by level", np.round(m.mean(0), 2))


if __name__ == "__main__":
    main()
