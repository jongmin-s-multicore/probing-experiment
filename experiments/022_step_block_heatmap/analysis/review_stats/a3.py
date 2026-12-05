from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, MODES, R, arr


def main() -> None:
    np.set_printoptions(precision=3, suppress=True, linewidth=220)
    T = 4.302653
    OL, TF = 0, 1
    print("== S2 noise")
    for probe in ("retrained", "fixed_ruler"):
        for cond in CONDS:
            a = arr(probe, cond, "r2_unseen")
            sd = a.std(0, ddof=1)
            ps = np.array([R["cells"][probe][f"exp002_{cond}_s{s}"]["r2_probe_seeds_unseen"] for s in range(3)], float)
            psd = ps.std(1, ddof=1).mean(0)
            for mi, mn in enumerate(MODES):
                print(probe, cond, mn, "train-seed SD median %.4f  p90 %.4f max %.4f | probe-seed SD median %.5f max %.5f" % (
                    np.median(sd[mi]), np.percentile(sd[mi], 90), sd[mi].max(), np.median(psd[mi]), psd[mi].max()))
            jit = []
            for mi in (OL, TF):
                for s in range(3):
                    for k in range(12):
                        y = a[s, mi, k, 1:7]
                        x = np.arange(1, 7)
                        c = np.polyfit(x, y, 1)
                        jit.append(np.std(y - np.polyval(c, x), ddof=2))
            print("   node jitter (resid SD about linear trend over h1..h6) median %.4f p90 %.4f" % (np.median(jit), np.percentile(jit, 90)))
            cs = []
            for k in range(12):
                res = []
                for s in range(3):
                    y = a[s, TF, k, 1:7]
                    x = np.arange(1, 7)
                    c = np.polyfit(x, y, 1)
                    res.append(y - np.polyval(c, x))
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    cs.append(np.corrcoef(res[i], res[j])[0, 1])
            print("   TF node-residual pattern corr across train seeds: median %.2f, frac>0.5 %.2f" % (np.median(cs), np.mean(np.array(cs) > 0.5)))
    for cond in CONDS:
        al = np.array([R["cells"]["retrained"][f"exp002_{cond}_s{s}"]["alpha_probe_seeds"] for s in range(3)], float)
        u, c = np.unique(al, return_counts=True)
        print("retrained alpha", cond, dict(zip(u, c)))
        al = np.array([R["cells"]["fixed_ruler"][f"exp002_{cond}_s{s}"]["alpha_probe_seeds"] for s in range(3)], float)
        u, c = np.unique(al, return_counts=True)
        print("fixed alpha", cond, dict(zip(u, c)))
    print("== S3 OL-TF at out, unseen")
    for probe in ("retrained", "fixed_ruler", "transfer"):
        for cond in CONDS:
            for role in ("unseen", "trained"):
                a = arr(probe, cond, "r2_" + role)
                ni = -1 if probe == "transfer" else 7
                d = a[:, OL, :, ni] - a[:, TF, :, ni]
                m = d.mean(0)
                s = d.std(0, ddof=1)
                print(probe, cond, role, "OL-TF mean", np.round(m, 3).tolist())
                print("     SD", np.round(s, 3).tolist(), "neg seeds", [int((d[:, k] < 0).sum()) for k in range(12)])
                print("     CI95 excludes 0 (t df2) steps:", [k + 1 for k in range(12) if abs(m[k]) > T * s[k] / np.sqrt(3)])


if __name__ == "__main__":
    main()
