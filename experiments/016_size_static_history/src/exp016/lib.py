"""Numerical core of experiment 016 (numpy only). No I/O.

Pieces
- ridge via sufficient statistics (Gram subtraction, one eigh per fit; all alphas at once), cross-fitting over groups (levels or episode folds)
- protocols: lolo (leave-one-level-out over the 9 test levels), group_cv (episode folds stratified by level), train3 (train rows of a060/ind/a160 -> test rows; descriptive)
- S1: per fold: standardise X, inner cross-fit of the linear reader s_z (alpha chosen by inner out-of-group MSE), 2nd stage ridge of s on [M] and on [M, s_z] (M = 5 mask features + quadratic terms)
- S2: per fold: window features -> standardise -> PCA to at most r columns (capacity matched across H) -> ridge with the same inner cross-fit
- per-episode SSE bookkeeping so that bootstrap CIs need no refit (the CI therefore excludes reader-fit variance; documented in README)
- stratified bootstrap, area-bin stratified permutation of labels
- verdict functions (pure; thresholds are arguments read from config by the caller)"""
from __future__ import annotations

import numpy as np

NOT_EVAL, MET, NOT_MET = "not_evaluable", "criterion_met", "criterion_not_met"


# ------------------------------------------------------------------------------------------------ mask features
def mask5(raw):
    """raw (...,3) [area px, bbox w, bbox h] -> log area, log w, log h, log bbox area, area / bbox area. Same as exp002.probes.mask_baseline_features (selftest compares)."""
    raw = np.asarray(raw, np.float64)
    a, w, h = (np.maximum(raw[..., i], 1.0) for i in range(3))
    return np.stack([np.log(a), np.log(w), np.log(h), np.log(w * h), a / (w * h)], -1)


def poly2(Z):
    """(n,p) -> (n, p + p(p+1)/2): linear terms and all squares / cross products (5 -> 20 columns)."""
    Z = np.asarray(Z, np.float64)
    p = Z.shape[1]
    cols = [Z] + [(Z[:, i] * Z[:, j])[:, None] for i in range(p) for j in range(i, p)]
    return np.concatenate(cols, 1)


def col_std_fit(X):
    mu = X.mean(0)
    sd = X.std(0)
    return mu, np.where(sd < 1e-8, 1.0, sd)


# ------------------------------------------------------------------------------------------------ ridge by sufficient statistics
def ss_of(X, y):
    return {"n": int(len(y)), "sx": X.sum(0), "sy": float(y.sum()), "sxx": X.T @ X, "sxy": X.T @ y}


def ss_sub(a, b):
    return {"n": a["n"] - b["n"], "sx": a["sx"] - b["sx"], "sy": a["sy"] - b["sy"], "sxx": a["sxx"] - b["sxx"], "sxy": a["sxy"] - b["sxy"]}


def ridge_path(ss):
    """Eigen-decomposition of the centred Gram of a sufficient-statistics record; predictions for any alpha vector are then cheap."""
    n = ss["n"]
    if n < 2:
        raise ValueError("ridge fit with %d samples" % n)
    mx, my = ss["sx"] / n, ss["sy"] / n
    Sxx = ss["sxx"] - n * np.outer(mx, mx)
    Sxy = ss["sxy"] - n * mx * my
    w, V = np.linalg.eigh((Sxx + Sxx.T) / 2)
    return {"mx": mx, "my": my, "w": np.maximum(w, 0.0), "V": V, "b": V.T @ Sxy}


def predict_path(fit, X, alphas):
    """(n_x, n_alpha) predictions: my + (X - mx) V diag(1 / (w + alpha)) V^T Sxy."""
    alphas = np.asarray(alphas, np.float64)
    Z = (X - fit["mx"]) @ fit["V"]
    coef = fit["b"][:, None] / (fit["w"][:, None] + alphas[None, :])
    return fit["my"] + Z @ coef


def ridge_fit_predict(Xtr, ytr, Xte, lam):
    return predict_path(ridge_path(ss_of(Xtr, ytr)), Xte, [lam])[:, 0]


def crossfit(X, y, groups, alphas):
    """Out-of-group predictions for every alpha. groups: list of index arrays partitioning range(len(y)). Returns (k, oof_slope at k, fit on all, oof_slope all alphas, oof incl. intercept all alphas).
    alpha is chosen by the out-of-group MSE of the full prediction (intercept included). `oof_slope` is the prediction WITHOUT the fold's intercept, (x - fold mean x) w: a reader
    whose intercept is the training label mean of the fold would otherwise carry the leave-one-group-out mean shift (anti-correlated with the left-out group's labels) into the
    second stage; the slope part carries only what the features say."""
    tot = ss_of(X, y)
    oof = np.empty((len(y), len(alphas)))
    oof_s = np.empty((len(y), len(alphas)))
    for g in groups:
        fit = ridge_path(ss_sub(tot, ss_of(X[g], y[g])))
        p = predict_path(fit, X[g], alphas)
        oof[g] = p
        oof_s[g] = p - fit["my"]
    mse = ((oof - y[:, None]) ** 2).mean(0)
    k = int(np.argmin(mse))
    return k, oof_s[:, k], ridge_path(tot), oof_s, oof


def groups_of(labels):
    labels = np.asarray(labels)
    return [np.where(labels == g)[0] for g in np.unique(labels)]


# ------------------------------------------------------------------------------------------------ protocols
def _fold_ids(n, k, rng):
    ids = np.arange(n) % k
    rng.shuffle(ids)
    return ids


def make_protocols(level, n_train, n_test, pcfg):
    """level (E,) integer level index per cache row (train rows first, then test rows). Returns {name: [fold dict]}; fold = {train, test, inner (label per train row), tag}.
    Rows are cache rows. lolo: hold out one of the 9 test levels, train on the other 8 test levels, inner groups = levels. group_cv: k episode folds stratified by level, inner = random
    episode folds. train3: train rows -> all test rows (one fold), inner = random episode folds."""
    level = np.asarray(level)
    test_rows = np.arange(n_train, n_train + n_test)
    train_rows = np.arange(n_train)
    out = {"lolo": [], "group_cv": [], "train3": []}
    for L in sorted(set(level[test_rows].tolist())):
        te = test_rows[level[test_rows] == L]
        tr = test_rows[level[test_rows] != L]
        out["lolo"].append({"train": tr, "test": te, "inner": level[tr].copy(), "tag": "level_%d" % L})
    k, sd = int(pcfg["group_cv"]["k"]), int(pcfg["group_cv"]["seed"])
    kin, sdi = int(pcfg["inner_group_cv"]["k"]), int(pcfg["inner_group_cv"]["seed"])
    rng = np.random.RandomState(sd)
    fold_of = np.zeros(len(level), int)
    for L in sorted(set(level[test_rows].tolist())):
        rr = test_rows[level[test_rows] == L]
        fold_of[rr] = _fold_ids(len(rr), k, rng)
    for f in range(k):
        te = test_rows[fold_of[test_rows] == f]
        tr = test_rows[fold_of[test_rows] != f]
        r2 = np.random.RandomState(sdi + f)
        out["group_cv"].append({"train": tr, "test": te, "inner": _fold_ids(len(tr), kin, r2), "tag": "fold_%d" % f})
    r2 = np.random.RandomState(sdi + 99)
    out["train3"].append({"train": train_rows, "test": test_rows, "inner": _fold_ids(len(train_rows), kin, r2), "tag": "train3"})
    return out


# ------------------------------------------------------------------------------------------------ S1
def s1_fold(Xtr, ytr, Mtr, gtr, Xte, Mte, alphas, lam2):
    """Xtr (n,d) reader inputs, ytr (n,) labels, Mtr (n,5) globally standardised mask features, gtr (n,) inner group labels. Returns (pred M, pred [M, s_z], s_z, alpha)."""
    mu, sd = col_std_fit(Xtr)
    Xs, Xt = (Xtr - mu) / sd, (Xte - mu) / sd
    k, z_tr, full, _, _ = crossfit(Xs, ytr, groups_of(gtr), alphas)
    z_te = predict_path(full, Xt, alphas)[:, k] - full["my"]           # slope part only (see crossfit)
    Ptr, Pte = poly2(Mtr), poly2(Mte)
    pm, ps = col_std_fit(Ptr)
    Ptr, Pte = (Ptr - pm) / ps, (Pte - pm) / ps
    p0 = ridge_fit_predict(Ptr, ytr, Pte, lam2)
    zm, zs = z_tr.mean(), max(z_tr.std(), 1e-8)
    A_tr = np.concatenate([Ptr, ((z_tr - zm) / zs)[:, None]], 1)
    A_te = np.concatenate([Pte, ((z_te - zm) / zs)[:, None]], 1)
    p1 = ridge_fit_predict(A_tr, ytr, A_te, lam2)
    return p0, p1, z_te, float(alphas[k])


def s1_run(rep, M5z, s, folds, eval_rows, fps, alphas, lam2, spy=None):
    """rep (E,8,d) pooled representation, M5z (E,8,5), s (E,) labels, folds: list of fold dicts, eval_rows (n_eval,) cache rows (sorted), fps frame positions.
    Returns dict of (n_eval, len(fps)) arrays pm (M only), pmz (M and s_z), pz (s_z alone), plus the chosen alphas. Each fold fits on rows[train] only; labels of the test rows are never read."""
    nfp = len(fps)
    pos = {int(r): i for i, r in enumerate(eval_rows)}
    out = {k: np.full((len(eval_rows), nfp), np.nan) for k in ("pm", "pmz", "pz")}
    alph = []
    for f in folds:
        tr, te = np.asarray(f["train"]), np.asarray(f["test"])
        if spy is not None:
            spy(f)
        d = rep.shape[-1]
        Xtr = rep[tr][:, fps].reshape(-1, d).astype(np.float64)
        Xte = rep[te][:, fps].reshape(-1, d).astype(np.float64)
        Mtr = M5z[tr][:, fps].reshape(-1, M5z.shape[-1])
        Mte = M5z[te][:, fps].reshape(-1, M5z.shape[-1])
        ytr = np.repeat(s[tr], nfp).astype(np.float64)
        gtr = np.repeat(np.asarray(f["inner"]), nfp)
        p0, p1, z, a = s1_fold(Xtr, ytr, Mtr, gtr, Xte, Mte, alphas, lam2)
        ix = np.array([pos[int(r)] for r in te])
        out["pm"][ix] = p0.reshape(len(te), nfp)
        out["pmz"][ix] = p1.reshape(len(te), nfp)
        out["pz"][ix] = z.reshape(len(te), nfp)
        alph.append(a)
    out["alphas"] = alph
    return out


def s1_mask_only(M5z, s, folds, eval_rows, fps, lam2):
    """Mask-only prediction (poly2 of M) without any reader: used by stage0 (no representation involved)."""
    nfp = len(fps)
    pos = {int(r): i for i, r in enumerate(eval_rows)}
    out = np.full((len(eval_rows), nfp), np.nan)
    for f in folds:
        tr, te = np.asarray(f["train"]), np.asarray(f["test"])
        Ptr, Pte = poly2(M5z[tr][:, fps].reshape(-1, M5z.shape[-1])), poly2(M5z[te][:, fps].reshape(-1, M5z.shape[-1]))
        pm, ps = col_std_fit(Ptr)
        p = ridge_fit_predict((Ptr - pm) / ps, np.repeat(s[tr], nfp), (Pte - pm) / ps, lam2)
        out[np.array([pos[int(r)] for r in te])] = p.reshape(len(te), nfp)
    return out


# ------------------------------------------------------------------------------------------------ S2
def s2_fold(Wtr, ytr, gtr, Wte, r, alphas):
    mu, sd = col_std_fit(Wtr)
    A, B = (Wtr - mu) / sd, (Wte - mu) / sd
    if A.shape[1] > r:
        _, _, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False)
        P = Vt[:r].T
        A, B = A @ P, B @ P
    k, _, full, _, _ = crossfit(A, ytr, groups_of(gtr), alphas)
    return predict_path(full, B, alphas)[:, k], int(A.shape[1]), float(alphas[k])


def s2_run(W, s, folds, eval_rows, r, alphas):
    """W (E, D) one window feature row per episode. Returns (pred (n_eval,), reader input dims per fold, alphas)."""
    pos = {int(x): i for i, x in enumerate(eval_rows)}
    pred = np.full(len(eval_rows), np.nan)
    dims, alph = [], []
    for f in folds:
        tr, te = np.asarray(f["train"]), np.asarray(f["test"])
        p, dd, a = s2_fold(W[tr].astype(np.float64), s[tr].astype(np.float64), np.asarray(f["inner"]), W[te].astype(np.float64), r, alphas)
        pred[np.array([pos[int(x)] for x in te])] = p
        dims.append(dd)
        alph.append(a)
    return pred, dims, alph


def window_rep(rep, idx, order=None):
    """(E,8,d), frame positions idx -> (E, len(idx)*d). order (E,len(idx)) optional per-row permutation of the positions inside idx (time shuffle)."""
    idx = np.asarray(idx)
    if order is None:
        return rep[:, idx].reshape(rep.shape[0], -1)
    g = idx[order]
    return rep[np.arange(rep.shape[0])[:, None], g].reshape(rep.shape[0], -1)


def mask_poly_frames(M5z):
    """(E,8,5) -> (E,8,20): per-frame quadratic mask features (poly2)."""
    E, F, p = M5z.shape
    return poly2(M5z.reshape(E * F, p)).reshape(E, F, -1)


# ------------------------------------------------------------------------------------------------ R2 bookkeeping and bootstrap
def sse_ep(s_eval, pred):
    """per-episode sum over frames of the squared error; pred (n,) or (n,nfp)."""
    pred = pred.reshape(len(s_eval), -1)
    return ((s_eval[:, None] - pred) ** 2).sum(1)


def sst_ep(s_eval, nfp):
    return nfp * (s_eval - s_eval.mean()) ** 2


def r2_from(sse, sst, sel=None):
    if sel is not None:
        sse, sst = sse[sel], sst[sel]
    return float(1.0 - sse.sum() / sst.sum())


def strat_boot_indices(level_eval, n, seed):
    """(n, n_eval) positions: within every level, episodes are redrawn with replacement (level sizes preserved). Same indices for every model / seed / window (paired)."""
    rng = np.random.RandomState(seed)
    lv = np.asarray(level_eval)
    parts = [np.where(lv == L)[0] for L in sorted(set(lv.tolist()))]
    return np.concatenate([p[rng.randint(0, len(p), size=(n, len(p)))] for p in parts], 1)


def ci_of(bt, ci):
    a = (1.0 - ci) / 2.0 * 100
    return float(np.percentile(bt, a)), float(np.percentile(bt, 100 - a))


def boot_r2(sse, sst, ix):
    return 1.0 - sse[ix].sum(1) / sst[ix].sum(1)


def stratified_perm_labels(s_eval, key, n_bins, rng):
    """Permute labels among episodes of the same key-quantile bin (key = episode window mean log area). Returns permuted copy; label multiset per bin is preserved."""
    edges = np.quantile(key, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.searchsorted(edges, key, side="right")
    out = s_eval.copy()
    for g in np.unique(b):
        idx = np.where(b == g)[0]
        out[idx] = s_eval[rng.permutation(idx)]
    return out, b


def resid_corr(zhat, logarea, level_eval):
    """corr over samples of (zhat - level mean) with (log area - level mean); zhat, logarea (n_eval, nfp)."""
    a, b = [], []
    for L in sorted(set(np.asarray(level_eval).tolist())):
        m = np.asarray(level_eval) == L
        a.append((zhat[m] - zhat[m].mean()).ravel())
        b.append((logarea[m] - logarea[m].mean()).ravel())
    a, b = np.concatenate(a), np.concatenate(b)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------------------------------------ verdicts
def _fin(x):
    return x is not None and np.isfinite(x)


def judge_s1(per_seed_D, D_mean, ci_lo, ci_hi, thr, required_seeds, baselines, ci_lower_gt=0.0, all_seeds_gt=0.0):
    """per_seed_D {seed: D_k or None} (primary protocol lolo, late window). D_mean = mean over required seeds. baselines {name: excess R2 or None} (report-only controls).
    criterion_met iff D_mean >= thr and ci_lo > ci_lower_gt and D_k > all_seeds_gt for every required seed. not_evaluable if any required seed is missing / non-finite
    (then the available values are reported as exploratory). The wording 'detected' is not allowed when any baseline excess >= thr."""
    req = [int(x) for x in required_seeds]
    have = {k: v for k, v in per_seed_D.items() if _fin(v)}
    missing = [k for k in req if k not in have]
    base_hi = {k: v for k, v in baselines.items() if _fin(v) and v >= thr}
    base_na = [k for k, v in baselines.items() if not _fin(v)]
    res = {"threshold": thr, "required_seeds": req, "per_seed_D": {str(k): (float(v) if _fin(v) else None) for k, v in per_seed_D.items()}, "D_S1": (float(D_mean) if _fin(D_mean) else None),
           "ci_lo": (float(ci_lo) if _fin(ci_lo) else None), "ci_hi": (float(ci_hi) if _fin(ci_hi) else None), "baselines_excess_r2": {k: (float(v) if _fin(v) else None) for k, v in baselines.items()},
           "baselines_at_or_above_threshold": sorted(base_hi), "baselines_not_available": sorted(base_na)}
    if missing or not (_fin(D_mean) and _fin(ci_lo)):
        res.update(status=NOT_EVAL, reason="required seed(s) %s missing or non-finite D_S1/CI; reported values are exploratory (e.g. seed 0 only)" % missing if missing else "D_S1 or CI non-finite",
                   exploratory_per_seed_D={str(k): float(v) for k, v in have.items()}, detection_wording_allowed=False,
                   reading="not_evaluable: S1 판정 불가 (필요 seed 누락 또는 비유한 값). 값은 탐색용이다.")
        return res
    c1, c2, c3 = bool(D_mean >= thr), bool(ci_lo > ci_lower_gt), all(have[k] > all_seeds_gt for k in req)
    res["conditions"] = {"D_S1_ge_threshold": c1, "ci_lo_gt_0": c2, "all_seeds_D_gt_0": bool(c3)}
    met = c1 and c2 and c3
    res["status"] = MET if met else NOT_MET
    allowed = met and not base_hi
    res["detection_wording_allowed"] = bool(allowed)
    if not met:
        res["reading"] = "criterion_not_met: 조건 %s 미충족. '(b) predictor 학습이 면적 외 정지 단서를 random-init 이상으로 더하지 않는다' 가 반증 조건의 문장이다 (hypotheses.md 016)." % [k for k, v in res["conditions"].items() if not v]
    elif base_hi:
        res["reading"] = ("criterion_met 이지만 보고만 기준선 %s 의 초과 R2 가 문턱 %.3f 이상이다 (hypotheses.md 016 공통 규칙). 사전 규칙이 기계적으로 충족됨까지만 기록하고 판정 문구를 붙이지 않는다."
                          % ({k: res["baselines_excess_r2"][k] for k in sorted(base_hi)}, thr))
    else:
        res["reading"] = "criterion_met: D_S1 >= 문턱, CI 하한 > 0, seed 전부 > 0. 면적 외 '정지' 단서일 뿐 동역학이 아니다 (num_hist 1). 인코더 층에서만 양수면 DINOv2 의 성질이다."
    return res


def judge_s2(D, ci_lo, ci_hi, thr, baselines, ci_lower_gt=0.0):
    """criterion_met iff D_S2 >= thr and ci_lo > ci_lower_gt. baselines {name: D_S2-analog or None}; any >= thr forbids the wording 'detected'."""
    base_hi = {k: v for k, v in baselines.items() if _fin(v) and v >= thr}
    res = {"threshold": thr, "D_S2": (float(D) if _fin(D) else None), "ci_lo": (float(ci_lo) if _fin(ci_lo) else None), "ci_hi": (float(ci_hi) if _fin(ci_hi) else None),
           "baselines_D_analog": {k: (float(v) if _fin(v) else None) for k, v in baselines.items()}, "baselines_at_or_above_threshold": sorted(base_hi),
           "baselines_not_available": sorted(k for k, v in baselines.items() if not _fin(v))}
    if not (_fin(D) and _fin(ci_lo)):
        res.update(status=NOT_EVAL, reason="D_S2 or CI non-finite / missing", detection_wording_allowed=False, reading="not_evaluable: S2 판정 불가.")
        return res
    c1, c2 = bool(D >= thr), bool(ci_lo > ci_lower_gt)
    res["conditions"] = {"D_S2_ge_threshold": c1, "ci_lo_gt_0": c2}
    met = c1 and c2
    res["status"] = MET if met else NOT_MET
    res["detection_wording_allowed"] = bool(met and not base_hi)
    if not met:
        res["reading"] = "criterion_not_met: 조건 %s 미충족. '이력 이득은 면적 이력으로 설명된다' 가 반증 조건의 문장이다 (hypotheses.md 016)." % [k for k, v in res["conditions"].items() if not v]
    elif base_hi:
        res["reading"] = "criterion_met 이지만 보고만 기준선 %s 의 D_S2 유사값이 문턱 %.3f 이상이다. 사전 규칙이 기계적으로 충족됨까지만 기록하고 판정 문구를 붙이지 않는다." % ({k: res["baselines_D_analog"][k] for k in sorted(base_hi)}, thr)
    else:
        res["reading"] = "criterion_met: D_S2 >= 문턱, CI 하한 > 0. 데이터와 동결 인코더의 성질이며 world model 의 성질이 아니다 (모델 문맥은 프레임 0 한 장)."
    return res
