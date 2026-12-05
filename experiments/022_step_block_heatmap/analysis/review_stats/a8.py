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
    OL, TF = 0, 1
    print("== node-to-node (adjacent) changes, retrained unseen, TF: per condition, over 12 steps x 7 transitions = 84 contrasts")
    for probe in ("retrained", "fixed_ruler"):
        for cond in CONDS:
            for mi, mn in ((TF, "TF"), (OL, "OL")):
                a = arr(probe, cond, "r2_unseen")[:, mi]
                d = np.diff(a, axis=2)
                m = d.mean(0)
                s = d.std(0, ddof=1)
                cnt_same = (np.sign(d) == np.sign(m)[None]).all(0)
                print(f"{probe} {cond} {mn}: |mean adjacent change| median {np.median(np.abs(m)):.4f} p90 {np.percentile(np.abs(m), 90):.4f} max {np.abs(m).max():.3f}; seed SD median {np.median(s):.4f}; share with 3/3 same sign {cnt_same.mean():.2f}; share |mean|>2*SD {(np.abs(m) > 2 * s).mean():.2f}")
                rng = (a.max(2) - a.min(2)).mean(0)
                print("    node range (max-min over 8 nodes) by step", np.round(rng, 3).tolist())
    print("== step-to-step changes (out node), mean|.| over adjacent steps")
    for probe in ("retrained", "fixed_ruler"):
        for cond in CONDS:
            for mi, mn in ((TF, "TF"), (OL, "OL")):
                a = arr(probe, cond, "r2_unseen")[:, mi, :, 7]
                d = np.diff(a, axis=1)
                print(probe, cond, mn, "mean adj-step change by transition", np.round(d.mean(0), 3).tolist(), " mean|.| %.3f" % np.abs(d.mean(0)).mean())
    print("== mean |out-h0| over steps vs mean |step adj change| at out, unseen retrained")
    for cond in CONDS:
        for mi, mn in ((TF, "TF"), (OL, "OL")):
            a = arr("retrained", cond, "r2_unseen")[:, mi]
            w = np.abs((a[:, :, 7] - a[:, :, 0]).mean(0)).mean()
            b = np.abs(np.diff(a[:, :, 7], axis=1).mean(0)).mean()
            print(cond, mn, "within-step mean|out-h0| %.3f ; between-step mean|adj| %.3f ; total step1->12 at out %.3f" % (w, b, (a[:, 11, 7] - a[:, 0, 7]).mean()))


if __name__ == "__main__":
    main()
