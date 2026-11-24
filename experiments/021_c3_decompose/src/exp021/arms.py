"""Error split and perturbation arms (numpy only, readout-free).
Split of the ind rollout error e (196,D) at frame k, from the REAL coverage of the DONOR ind episode (the episode the error came from): C = patches with real coverage > 0 in ANY frame 0..k plus every patch within
chessboard distance `dist` (2) of such a patch; B = the rest. B and C partition the 196 patches. No readout is involved. Limit (design doc): a predicted cloth outside C puts cloth content into B."""
from __future__ import annotations

import numpy as np

GRID = 14


def c_mask(cov_donor, k, dist=2):
    """cov_donor (13,196) real patch coverage of frames 0..12 of the donor ind episode -> (196,) bool, True = C patch."""
    cov = np.asarray(cov_donor, np.float32)
    cl = (cov[:k + 1] > 0).any(0).reshape(GRID, GRID)
    pad = np.pad(cl, dist)
    out = np.zeros_like(cl)
    for dy in range(-dist, dist + 1):
        for dx in range(-dist, dist + 1):
            out |= pad[dist + dy:dist + dy + GRID, dist + dx:dist + dx + GRID]
    return out.reshape(-1)


def split_masks(cov_donor, k, dist=2):
    c = c_mask(cov_donor, k, dist)
    return ~c, c                                   # B, C


def norm_shares(e, B, C):
    """Error-norm shares of B and C: L2 (sum of patch norms) and squared (sum of squared patch norms). Returns dict."""
    n = np.linalg.norm(np.asarray(e, np.float64), axis=-1)
    tot1, tot2 = float(n.sum()), float((n ** 2).sum())
    return {"n_B": int(B.sum()), "n_C": int(C.sum()), "norm_sum_total": tot1,
            "share_B_l2": float(n[B].sum() / tot1) if tot1 > 0 else None, "share_C_l2": float(n[C].sum() / tot1) if tot1 > 0 else None,
            "share_B_sq": float((n[B] ** 2).sum() / tot2) if tot2 > 0 else None, "share_C_sq": float((n[C] ** 2).sum() / tot2) if tot2 > 0 else None}


def gauss_like(e, rng):
    """Isotropic Gaussian vectors whose patch norms equal the patch norms of e."""
    e = np.asarray(e, np.float32)
    g = rng.randn(*e.shape).astype(np.float32)
    gn = np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)
    return g * (np.linalg.norm(e, axis=-1, keepdims=True) / gn)


def perm_like(e, rng):
    """Whole error vectors permuted between patches (norm multiset kept, location destroyed)."""
    e = np.asarray(e, np.float32)
    return e[rng.permutation(e.shape[0])]


def make_deltas(e, B, C, e_own, rng_perm, rng_gauss, scales):
    """dict arm -> (196,D) float32 perturbation added to the real tokens. Arms: full, B_only, C_only, perm, gauss, own and B_x<s>, C_x<s> (scales)."""
    e = np.asarray(e, np.float32)
    Bm, Cm = B.astype(np.float32)[:, None], C.astype(np.float32)[:, None]
    d = {"full": e, "B_only": e * Bm, "C_only": e * Cm, "perm": perm_like(e, rng_perm), "gauss": gauss_like(e, rng_gauss), "own": np.asarray(e_own, np.float32)}
    for comp, m in (("B", Bm), ("C", Cm)):
        for s in scales:
            d["%s_x%g" % (comp, s)] = e * m * np.float32(s)
    return d
