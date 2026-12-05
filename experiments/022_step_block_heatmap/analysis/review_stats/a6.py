from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, DEFAULT_CACHE_MAIN, R


def ridge(X, yv, alpha):
    X = np.asarray(X, np.float64)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    ym = yv.mean()
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (yv - ym))
    return lambda Z: ((np.asarray(Z, np.float64) - mu) / sd) @ w + ym


def main() -> None:
    D = DEFAULT_CACHE_MAIN
    with open(D / "data" / "episodes.json", encoding="utf-8") as f:
        eps = json.load(f)
    y = np.array([e["nominal_log_area"] for e in eps])
    runs = [(c, s) for c in CONDS for s in range(3)]
    nodes = {"h0": 0, "out": 7}
    preds = {}
    t0 = time.time()
    for c, s in runs:
        run = f"exp002_{c}_s{s}"
        pooled = np.load(D / f"extract/{run}/pooled.npy", mmap_mode="r")
        C = R["cells"]
        for mi in (0, 1, 2):
            for nn, ni in nodes.items():
                for k in range(12):
                    Xtr = np.asarray(pooled[:900, mi, k, ni], np.float32)
                    Xte = np.asarray(pooled[900:, mi, k, ni], np.float32)
                    al = np.array(C["retrained"][run]["alpha_probe_seeds"])[:, mi, k, ni]
                    preds[(c, s, "retrained", mi, nn, k)] = np.mean([ridge(Xtr, y[:900], a)(Xte) for a in al], 0).astype(np.float32)
        for nn, ni in nodes.items():
            Xtr = np.asarray(pooled[:900, 1, :, ni], np.float32).reshape(900 * 12, -1)
            ytr = np.repeat(y[:900], 12)
            for mi in (0, 1, 2):
                for k in range(12):
                    al = np.array(C["fixed_ruler"][run]["alpha_probe_seeds"])[:, mi, k, ni]
                    Xte = np.asarray(pooled[900:, mi, k, ni], np.float32)
                    preds[(c, s, "fixed_ruler", mi, nn, k)] = np.mean([ridge(Xtr, ytr, a)(Xte) for a in al], 0).astype(np.float32)
        print(run, time.time() - t0, flush=True)
    out_pkl = Path(os.environ.get("EXP022_PREDS_PKL", str(HERE / "preds022.pkl")))
    with open(out_pkl, "wb") as f:
        pickle.dump(preds, f)


if __name__ == "__main__":
    main()
