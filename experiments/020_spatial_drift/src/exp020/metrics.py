"""Pure numpy metrics of experiment 020 (no torch, no cv2): size-curve slope S_k with explicit zero handling, episode-cluster bootstrap, region partition
from the real mask, signed foreground-score change, signed distance to the real edge, calibration evaluators (C1/C2/C3). Nothing here interprets."""
from __future__ import annotations

import numpy as np

GRID = 14
P = GRID * GRID
R_NAMES = ["R1", "R2", "R2p", "R3"]        # R1 cloth in ID boundary, R2 cloth outside it, R2' non-cloth inside it, R3 background


# ------------------------------------------------------------------------------------------------ size-curve slope
def slopes(pred, real, min_levels=3):
    """OLS slope of log(pred) on log(real) over the last axis (levels). Cells with pred <= 0, real <= 0 or non-finite are EXCLUDED from the regression
    (explicit zero handling, no flooring). Fewer than min_levels remaining levels -> NaN. Returns (slope (...), n_excluded (...) int)."""
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    valid = np.isfinite(pred) & np.isfinite(real) & (pred > 0) & (real > 0)
    x = np.log(np.where(valid, real, 1.0))
    y = np.log(np.where(valid, pred, 1.0))
    n = valid.sum(-1)
    nn = np.maximum(n, 1)
    mx = (x * valid).sum(-1) / nn
    my = (y * valid).sum(-1) / nn
    dx = (x - mx[..., None]) * valid
    sxx = (dx ** 2).sum(-1)
    sxy = (dx * (y - my[..., None])).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = sxy / sxx
    s = np.where((n >= min_levels) & (sxx > 1e-12), s, np.nan)
    return s, (pred.shape[-1] - n)


def level_means(area, lidx, n_levels):
    """area (E,K) -> (L,K) mean over the episodes of each level (NaN for a level without episodes)."""
    area = np.asarray(area, float)
    out = np.full((n_levels, area.shape[1]), np.nan)
    for l in range(n_levels):
        m = lidx == l
        if m.any():
            out[l] = area[m].mean(0)
    return out


def boot_indices(lidx, n_levels, n_boot, rng):
    """Episode-cluster bootstrap indices: for every level resample its EPISODES (whole rows, all frames together) with replacement.
    Returns a list (len L) of int arrays (B, n_l) of absolute episode indices (None for an empty level). Reuse the same list for every statistic (paired)."""
    out = []
    for l in range(n_levels):
        mem = np.where(lidx == l)[0]
        out.append(None if len(mem) == 0 else mem[rng.randint(0, len(mem), size=(n_boot, len(mem)))])
    return out


def boot_level_means(area, idx_list):
    """area (E,K), idx_list from boot_indices -> (B,L,K)."""
    area = np.asarray(area, float)
    B = next(i for i in idx_list if i is not None).shape[0]
    out = np.full((B, len(idx_list), area.shape[1]), np.nan)
    for l, idx in enumerate(idx_list):
        if idx is not None:
            out[:, l] = area[idx].mean(1)
    return out


def ci(x, alpha=0.05):
    """percentile CI of a bootstrap vector (NaN-aware). -> dict lo, hi, n_finite."""
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if len(f) == 0:
        return {"lo": None, "hi": None, "n_finite": 0}
    return {"lo": float(np.percentile(f, 100 * alpha / 2)), "hi": float(np.percentile(f, 100 * (1 - alpha / 2))), "n_finite": int(len(f))}


def size_curve(pred, real, lidx, n_levels, idx_list=None, min_levels=3):
    """S_k for every column k. pred, real (E,K) (areas at the same frames, real = real mask area). Returns dict:
    point (K,), n_excluded_point (K,), boot (B,K) or None, n_excluded_boot_mean (K,) or None."""
    pm, rm = level_means(pred, lidx, n_levels), level_means(real, lidx, n_levels)
    s, nex = slopes(pm.T, rm.T, min_levels)
    out = {"point": s, "n_excluded_point": nex, "boot": None, "n_excluded_boot_mean": None}
    if idx_list is not None:
        bp, br = boot_level_means(pred, idx_list), boot_level_means(real, idx_list)       # (B,L,K)
        sb, nb = slopes(np.moveaxis(bp, 1, 2), np.moveaxis(br, 1, 2), min_levels)          # (B,K)
        out["boot"], out["n_excluded_boot_mean"] = sb, nb.mean(0)
    return out


# ------------------------------------------------------------------------------------------------ regions from the REAL mask (patch coverage)
_ii, _jj = np.meshgrid(np.arange(GRID) + 0.5, np.arange(GRID) + 0.5, indexing="ij")
_CEN = np.stack([_ii.reshape(-1), _jj.reshape(-1)], 1)                                        # (196,2) patch centres (row, col)
_DIST = np.sqrt(((_CEN[:, None, :] - _CEN[None, :, :]) ** 2).sum(-1))                         # (196,196) patch-unit distances


def id_boundary_cov(cov, ratio):
    """Approximate ID cloth: the real coverage map scaled about its (coverage-weighted) centroid so that its area is real/ratio
    (linear factor 1/sqrt(ratio)); bilinear inverse mapping on the 14x14 patch grid, zero outside. ratio = nominal area ratio of the level (a248: 2.479)."""
    c = np.asarray(cov, float).reshape(GRID, GRID)
    tot = c.sum()
    if tot <= 0:
        return np.zeros(P)
    cr, cc = (c * _ii).sum() / tot, (c * _jj).sum() / tot
    s = float(np.sqrt(ratio))
    sr, sc = cr + (_ii - cr) * s - 0.5, cc + (_jj - cc) * s - 0.5                           # source coordinates in index space
    r0, c0 = np.floor(sr).astype(int), np.floor(sc).astype(int)
    fr, fc = sr - r0, sc - c0

    def g(r, cc_):
        ok = (r >= 0) & (r < GRID) & (cc_ >= 0) & (cc_ < GRID)
        o = np.zeros(r.shape)
        o[ok] = c[r[ok], cc_[ok]]
        return o
    v = (1 - fr) * (1 - fc) * g(r0, c0) + (1 - fr) * fc * g(r0, c0 + 1) + fr * (1 - fc) * g(r0 + 1, c0) + fr * fc * g(r0 + 1, c0 + 1)
    return v.reshape(-1)


def region_labels(cov, ratio, theta=0.5):
    """(196,) int in {0:R1, 1:R2, 2:R2', 3:R3}. cloth = cov >= theta; inside-ID = scaled coverage >= theta. A product of two binary masks: every patch gets exactly one label."""
    cloth = np.asarray(cov, float).reshape(-1) >= theta
    idin = id_boundary_cov(cov, ratio) >= theta
    return np.where(cloth, np.where(idin, 0, 1), np.where(idin, 2, 3)).astype(np.int8)


def region_means(excess, labels):
    """excess (K,196), labels (K,196) -> (means (K,4) NaN where empty, counts (K,4))."""
    excess, labels = np.asarray(excess, float), np.asarray(labels)
    K = excess.shape[0]
    mean, cnt = np.full((K, 4), np.nan), np.zeros((K, 4), int)
    for r in range(4):
        m = labels == r
        cnt[:, r] = m.sum(1)
        s = (excess * m).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[:, r] = np.where(cnt[:, r] > 0, s / np.maximum(cnt[:, r], 1), np.nan)
    return mean, cnt


def signed_excess(pred_score, real_score_k):
    """Signed foreground-score change of the prediction minus the real trajectory's change, both measured from the real frame 0:
    (pred_k - s_0) - (real_k - s_0) = pred_k - real_k.  Negative = the prediction erased foreground relative to reality, positive = filled."""
    return np.asarray(pred_score, float) - np.asarray(real_score_k, float)


def signed_distance(cov, theta=0.5):
    """Signed distance (patch units) of every patch centre to the REAL cloth edge: negative inside the cloth (distance to the nearest non-cloth patch), positive outside.
    Independent of the ID boundary. All-NaN if the frame has no cloth patch or no non-cloth patch."""
    m = np.asarray(cov, float).reshape(-1) >= theta
    if not m.any() or m.all():
        return np.full(P, np.nan)
    d_to_cloth = _DIST[:, m].min(1)
    d_to_bg = _DIST[:, ~m].min(1)
    return np.where(m, -d_to_bg, d_to_cloth)


def sd_curve(excess, sd, clip=4):
    """excess (K,196), sd (K,196) -> (sum (nb,), count (nb,)) over all frames and patches, bins round(sd) clipped to [-clip, clip]."""
    nb = 2 * clip + 1
    ok = np.isfinite(sd)
    b = np.clip(np.round(np.where(ok, sd, 0)), -clip, clip).astype(int) + clip
    s, c = np.zeros(nb), np.zeros(nb)
    np.add.at(s, b[ok], np.asarray(excess, float)[ok])
    np.add.at(c, b[ok], 1.0)
    return s, c


def flip_rates(pred_score, thr, real_cov, theta=0.5):
    """Erase / fill rates per frame (K,): erase = fraction of real-cloth patches (real cov >= theta) whose predicted score is below thr; fill = fraction of real non-cloth
    patches whose predicted score is >= thr. pred_score, real_cov (K,196); thr scalar (RP: the Youden tau of the source set, RK: 0.5)."""
    pc, rc = np.asarray(pred_score, float) >= thr, np.asarray(real_cov, float) >= theta
    with np.errstate(invalid="ignore", divide="ignore"):
        erase = np.where(rc.sum(1) > 0, (rc & ~pc).sum(1) / np.maximum(rc.sum(1), 1), np.nan)
        fill = np.where((~rc).sum(1) > 0, (~rc & pc).sum(1) / np.maximum((~rc).sum(1), 1), np.nan)
    return erase, fill


# ------------------------------------------------------------------------------------------------ calibration evaluators (bands from config)
def c1_eval(read_level_mean, real_level_mean, band, min_levels=3):
    """C1: per-level readout/real area ratio inside band for ALL levels and the size slope of the readout on real tokens inside band."""
    r, g = np.asarray(read_level_mean, float), np.asarray(real_level_mean, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = r / g
    s, nex = slopes(r, g, min_levels)
    ok_r = bool(np.all(np.isfinite(ratio)) and np.all((ratio >= band[0]) & (ratio <= band[1])))
    ok_s = bool(np.isfinite(s) and band[0] <= s <= band[1])
    return {"ratios": ratio.tolist(), "slope": float(s), "n_excluded": int(nex), "pass_ratios": ok_r, "pass_slope": ok_s, "pass": bool(ok_r and ok_s)}


def c2_eval(dA_read, dA_true, band, min_abs_true=1.0):
    """C2: ratio of summed readout area change to summed known area change inside band. Not evaluable (pass False) if the known change is ~0."""
    a, t = np.asarray(dA_read, float), np.asarray(dA_true, float)
    ok = np.isfinite(a) & np.isfinite(t)
    st, sa = float(t[ok].sum()), float(a[ok].sum())
    if abs(st) < min_abs_true or ok.sum() == 0:
        return {"ratio": None, "n_items": int(ok.sum()), "status": "not_evaluable", "pass": False}
    r = sa / st
    return {"ratio": r, "n_items": int(ok.sum()), "status": "ok", "pass": bool(band[0] <= r <= band[1])}


def c3_eval(A_pert, A_base, tol):
    """C3: |sum(A with added ind-rollout error) / sum(A of the real tokens) - 1| <= tol (the true area is unchanged)."""
    p, b = np.asarray(A_pert, float), np.asarray(A_base, float)
    ok = np.isfinite(p) & np.isfinite(b)
    sb = float(b[ok].sum())
    if ok.sum() == 0 or sb <= 0:
        return {"rel_change": None, "n_items": int(ok.sum()), "status": "not_evaluable", "pass": False}
    rel = float(p[ok].sum()) / sb - 1.0
    return {"rel_change": rel, "n_items": int(ok.sum()), "status": "ok", "pass": bool(abs(rel) <= tol)}


def monotone_violations(s_curve, tol=0.02):
    """Number of k where S_{k+1} - S_k > tol (S should not increase); NaN cells ignored. Recorded only, not used by a verdict."""
    s = np.asarray(s_curve, float)
    d = np.diff(s)
    return int(np.sum(d[np.isfinite(d)] > tol))
