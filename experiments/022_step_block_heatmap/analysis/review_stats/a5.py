from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import DEFAULT_CACHE_MAIN, R


def ridge(X, yv, alpha):
    X = np.asarray(X, np.float64)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    ym = yv.mean()
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (yv - ym))
    return lambda Z: ((np.asarray(Z, np.float64) - mu) / sd) @ w + ym


def r2(yv, h):
    return 1 - ((yv - h) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()


def main() -> None:
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    D = DEFAULT_CACHE_MAIN
    with open(D / "data" / "episodes.json", encoding="utf-8") as f:
        eps = json.load(f)
    part = np.array([e["part"] for e in eps])
    lvl = np.array([e["level"] for e in eps])
    y = np.array([e["nominal_log_area"] for e in eps])
    role = np.array([e["role"] for e in eps])
    tr = part == "train"
    te = ~tr
    assert tr[:900].all() and te[900:].all()
    LV = R["axes"]["levels"]
    rte = role[te]
    print("roles test", {r: int((rte == r).sum()) for r in set(rte)})
    unseen = rte != "trained"
    res = []
    for run in ("single_ind_s0", "multi_60_ind_160_s1"):
        pooled = np.load(D / f"extract/exp002_{run}/pooled.npy", mmap_mode="r")
        C = R["cells"]
        for (mn, mi, k, ni, nn) in (("OL", 0, 11, 7, "out"), ("OL", 0, 5, 0, "h0"), ("TF", 1, 11, 7, "out"), ("TF", 1, 5, 3, "h3"), ("OL", 0, 5, 7, "out")):
            Xtr = np.asarray(pooled[:900, mi, k, ni], np.float32)
            Xte = np.asarray(pooled[900:, mi, k, ni], np.float32)
            al = np.array(C["retrained"][f"exp002_{run}"]["alpha_probe_seeds"])[:, mi, k, ni]
            rr = [r2(y[900:][unseen], ridge(Xtr, y[:900], a)(Xte)[unseen]) for a in al]
            mine = np.mean(rr)
            stored = C["retrained"][f"exp002_{run}"]["r2_unseen"][mi][k][ni]
            P = np.mean([ridge(Xtr, y[:900], a)(Xte) for a in al], 0)
            yy = y[900:]
            sst = ((yy[unseen] - yy[unseen].mean()) ** 2).sum()
            lv = lvl[900:]
            b = w = 0
            for l in LV:
                m = (lv == l) & unseen
                if m.any():
                    b += m.sum() * (P[m].mean() - yy[m].mean()) ** 2
                    w += ((P[m] - P[m].mean()) ** 2).sum()
            print(f"{run} retrained {mn} step{k + 1} {nn}: mine {mine:.6f} stored {stored:.6f} diff {mine - stored:+.2e}; SSE/SST between {b / sst:.3f} within {w / sst:.3f}")
            res.append(dict(run=run, kind="retrained", mode=mn, step=k + 1, node=nn, mine=float(mine), stored=float(stored), between=float(b / sst), within=float(w / sst)))
        ni, tf = 7, 1
        Xtr = np.asarray(pooled[:900, tf, :, ni], np.float32).reshape(900 * 12, -1)
        ytr = np.repeat(y[:900], 12)
        for (mn, mi, k) in (("OL", 0, 11), ("TF", 1, 11), ("OL", 0, 5)):
            Xte = np.asarray(pooled[900:, mi, k, ni], np.float32)
            al = np.array(C["fixed_ruler"][f"exp002_{run}"]["alpha_probe_seeds"])[:, mi, k, ni]
            rr = [r2(y[900:][unseen], ridge(Xtr, ytr, a)(Xte)[unseen]) for a in al]
            stored = C["fixed_ruler"][f"exp002_{run}"]["r2_unseen"][mi][k][ni]
            print(f"{run} fixed {mn} step{k + 1} out: mine {np.mean(rr):.6f} stored {stored:.6f} diff {np.mean(rr) - stored:+.2e}")
            res.append(dict(run=run, kind="fixed", mode=mn, step=k + 1, node="out", mine=float(np.mean(rr)), stored=float(stored)))
    with open(HERE / "recompute_cells.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
