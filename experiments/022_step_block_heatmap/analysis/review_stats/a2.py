from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, arr


def main() -> None:
    np.set_printoptions(precision=3, suppress=True, linewidth=220)

    def ms(x, ax=0):
        return x.mean(ax), x.std(ax, ddof=1)

    OL, TF = 0, 1
    for probe in ("retrained", "fixed_ruler"):
        for cond in CONDS:
            for role in ("unseen", "trained"):
                a = arr(probe, cond, "r2_" + role)
                for mi, mn in ((TF, "TF"), (OL, "OL")):
                    w = a[:, mi, :, 7] - a[:, mi, :, 0]
                    m, s = ms(w)
                    print(f"[S1] {probe} {cond} {role} {mn} out-h0 by step(1..12): mean", np.round(m, 3).tolist())
                    print("      SD", np.round(s, 3).tolist(), " nsame-sign", [int((np.sign(w[:, k]) == np.sign(m[k])).sum()) for k in range(12)])
                    for ni, nn in ((0, "h0"), (7, "out")):
                        d = a[:, mi, 11, ni] - a[:, mi, 0, ni]
                        m2, s2 = ms(d)
                        print(f"      step12-step1 at {nn}: {m2:.3f} sd {s2:.3f} seeds {np.round(d, 3).tolist()}")


if __name__ == "__main__":
    main()
