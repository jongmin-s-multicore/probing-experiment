"""Size probes (CPU, numpy + scikit-learn only).

Protocols (config.probe.protocols), all with episode-level splits:
  strat_cv     (i)   train/test on the SAME latent type; GroupKFold over episodes stratified by size group
  logo         (i)   leave-one-group-out (test group never seen in training; one of the 9 sizes held out)
  gt_transfer  (ii)  train on GT encodings only, apply to predicted latents (tf1, ol) of held-out episodes
  upper        (iii) train on GT + predicted latents of all sizes (OoD included), test on held-out predicted latents (upper bound)
  heldout_size (iv)  train on GT encodings of the sizes the world model was trained on only (train_gids), test on every size's
                     gt / tf1 / ol of held-out episodes; results are summarised per role (trained / interp / extrap_*)
Models: ridge (alpha chosen on the first outer fold by inner GroupKFold, then reused) and a small MLP.
Never report R2 alone: every evaluation returns overall R2, within-group R2, size-class accuracy (exact and within +-1 neighbour class
over the ordered sizes), slope of predicted vs real
log-area, per-group bias, each with an episode-level cluster-bootstrap CI (resampling episodes within group).
Controls: label_permute (episode-level label shuffle), constant_mean, and extra latent types (random-init ViT, raw pixel grid).
"""
from __future__ import annotations

import warnings

import numpy as np


def _group_kfold_splits(groups, n_splits=3):
    """Deterministic greedy group K-fold matching sklearn.model_selection.GroupKFold."""
    try:
        from sklearn.model_selection import GroupKFold
        return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), None, groups))
    except ImportError:
        u, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        order = np.argsort(-counts, kind="mergesort")
        fold_sizes = np.zeros(n_splits, dtype=np.int64)
        group_fold = np.zeros(len(u), dtype=np.int64)
        for g_idx in order:
            f = int(np.argmin(fold_sizes))
            group_fold[g_idx] = f
            fold_sizes[f] += counts[g_idx]
        sample_fold = group_fold[inv]
        return [(np.where(sample_fold != f)[0], np.where(sample_fold == f)[0]) for f in range(n_splits)]


def _fit_ridge_np(X, y, alpha):
    """Closed-form Ridge regression (matches sklearn.linear_model.Ridge)."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    xm = X64.mean(0)
    ym = y64.mean(0)
    Xc = X64 - xm
    yc = y64 - ym
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(d), Xc.T @ yc)
    b = ym - xm @ w
    return w, b


class _NumpyRidge:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        self.coef_, self.intercept_ = _fit_ridge_np(X, y, self.alpha)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class _NumpyRidgeClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.classes_ = None
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = np.where(y[:, None] == self.classes_[None, :], 1.0, -1.0)
        self.coef_, self.intercept_ = _fit_ridge_np(X, Y, self.alpha)
        return self

    def predict(self, X):
        scores = np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
        return self.classes_[np.argmax(scores, axis=1)]


def _mlp_fallback(xtr, ytr, xte_list, hidden, max_iter, alpha, seed, is_clf=False):
    """Pure-numpy 1-hidden-layer ReLU MLP trained with mini-batch Adam + early stopping (no torch or sklearn required)."""
    rng = np.random.RandomState(int(seed))
    X = np.asarray(xtr, dtype=np.float32)
    n, d_in = X.shape
    if is_clf:
        classes = np.unique(ytr)
        k_out = len(classes)
        Y = np.eye(k_out, dtype=np.float32)[np.searchsorted(classes, ytr)]
    else:
        k_out = 1
        Y = np.asarray(ytr, dtype=np.float32).reshape(n, 1)

    scale1 = np.float32(np.sqrt(2.0 / max(d_in, 1)))
    scale2 = np.float32(np.sqrt(2.0 / max(hidden, 1)))
    W1 = rng.randn(d_in, hidden).astype(np.float32) * scale1
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.randn(hidden, k_out).astype(np.float32) * scale2
    b2 = np.zeros(k_out, dtype=np.float32)

    params = [W1, b1, W2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps = np.float32(1e-2), np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    wd = np.float32(float(alpha) / max(n, 1))
    bs = n if n <= 2048 else 512
    step = 0
    best_loss = np.inf
    no_improve = 0

    for _epoch in range(int(max_iter)):
        perm = rng.permutation(n) if n > bs else None
        ep_loss = 0.0
        for start in range(0, n, bs):
            idx_b = perm[start:start + bs] if perm is not None else slice(None)
            Xb = X[idx_b]
            Yb = Y[idx_b]
            nb = float(Xb.shape[0])
            step += 1
            Z1 = Xb @ W1 + b1
            H = np.maximum(Z1, np.float32(0.0))
            O = H @ W2 + b2
            if is_clf:
                O_shift = O - O.max(axis=1, keepdims=True)
                exp_O = np.exp(O_shift)
                P = exp_O / exp_O.sum(axis=1, keepdims=True)
                ep_loss += float(-np.sum(Yb * np.log(np.maximum(P, 1e-12))))
                dO = (P - Yb) / np.float32(nb)
            else:
                diff = O - Yb
                ep_loss += float(np.sum(diff * diff))
                dO = np.float32(2.0 / nb) * diff
            dW2 = H.T @ dO + wd * W2
            db2 = dO.sum(axis=0)
            dH = dO @ W2.T
            dZ1 = dH * (Z1 > 0.0)
            dW1 = Xb.T @ dZ1 + wd * W1
            db1 = dZ1.sum(axis=0)
            b1_corr = np.float32(1.0 - float(beta1) ** step)
            b2_corr = np.float32(1.0 - float(beta2) ** step)
            for idx, (p, g) in enumerate(zip(params, (dW1, db1, dW2, db2))):
                m_st[idx] = beta1 * m_st[idx] + (np.float32(1.0) - beta1) * g
                v_st[idx] = beta2 * v_st[idx] + (np.float32(1.0) - beta2) * (g * g)
                m_hat = m_st[idx] / b1_corr
                v_hat = v_st[idx] / b2_corr
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        mean_loss = ep_loss / max(n, 1)
        if best_loss - mean_loss > 1e-4:
            best_loss = mean_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 10:
                break

    preds = []
    for xt in xte_list:
        Xt = np.asarray(xt, dtype=np.float32)
        out = np.maximum(Xt @ W1 + b1, np.float32(0.0)) @ W2 + b2
        if is_clf:
            preds.append(classes[np.argmax(out, axis=1)])
        else:
            preds.append(out[:, 0].astype(np.float64))
    return preds


# ------------------------------------------------------------------------------ sample tables
class Samples:
    """Rows = (episode, frame). x: (N,F) float32; ep, k, grp, cls, y: (N,)."""

    def __init__(self, x, ep, k, grp, cls, y):
        self.x, self.ep, self.k, self.grp, self.cls, self.y = x, ep, k, grp, cls, y

    def __len__(self):
        return len(self.y)

    def subset(self, mask):
        return Samples(self.x[mask], self.ep[mask], self.k[mask], self.grp[mask], self.cls[mask], self.y[mask])


def make_samples(feat, area_real, ep_ids, grp_ids, cls_ids, k_first, k_label_offset=0):
    """feat: (E, T, F) latents for frames k_first .. k_first+T-1 of the E episodes in ep_ids.
    The label is log(area_real at frame k - k_label_offset) (k_label_offset=1: input frame of a teacher-forced pass)."""
    E, T, Fd = feat.shape
    ks = np.arange(k_first, k_first + T)
    y = np.log(np.maximum(area_real[:, ks - k_label_offset], 1).astype(np.float64))
    return Samples(
        feat.reshape(E * T, Fd).astype(np.float32),
        np.repeat(ep_ids, T), np.tile(ks, E), np.repeat(grp_ids, T), np.repeat(cls_ids, T), y.reshape(-1),
    )


def concat_samples(lst):
    return Samples(*[np.concatenate([getattr(s, a) for s in lst]) for a in ("x", "ep", "k", "grp", "cls", "y")])


# ------------------------------------------------------------------------------ splits
def strat_folds(ep_ids, ep_grp, n_folds, seed):
    """Assign each episode to a fold; every fold gets (nearly) every group. Returns {episode id: fold}."""
    rng = np.random.RandomState(seed)
    fold = {}
    for g in np.unique(ep_grp):
        eps = ep_ids[ep_grp == g].copy()
        rng.shuffle(eps)
        for i, e in enumerate(eps):
            fold[int(e)] = i % n_folds
    return fold


def logo_folds(ep_ids, ep_grp):
    return {int(e): int(g) for e, g in zip(ep_ids, ep_grp)}


# ------------------------------------------------------------------------------ probe fitting
def _standardize(xtr, xte_list):
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
    return (xtr - mu) / sd, [(x - mu) / sd for x in xte_list]


def pick_alpha(xtr, ytr, eptr, alphas, seed):
    """Inner GroupKFold(3) over train episodes (single eigendecomposition per fold when sklearn is absent)."""
    splits = _group_kfold_splits(eptr, n_splits=3)
    try:
        from sklearn.linear_model import Ridge as RidgeCls
        best, best_err = alphas[0], np.inf
        for a in alphas:
            err = 0.0
            for tr, va in splits:
                m = RidgeCls(alpha=a).fit(xtr[tr], ytr[tr])
                err += float(((m.predict(xtr[va]) - ytr[va]) ** 2).sum())
            if err < best_err:
                best, best_err = a, err
        return best
    except ImportError:
        X64 = np.asarray(xtr, dtype=np.float64)
        y64 = np.asarray(ytr, dtype=np.float64)
        errs = np.zeros(len(alphas), dtype=np.float64)
        for tr, va in splits:
            xm, ym = X64[tr].mean(0), y64[tr].mean()
            Xc, yc = X64[tr] - xm, y64[tr] - ym
            lam, V = np.linalg.eigh(Xc.T @ Xc)
            lam = np.maximum(lam, 0.0)
            rhs = V.T @ (Xc.T @ yc)
            Xva_V = (X64[va] - xm) @ V
            for i, a in enumerate(alphas):
                pred = ym + Xva_V @ (rhs / (lam + float(a)))
                errs[i] += float(((pred - y64[va]) ** 2).sum())
        return alphas[int(np.argmin(errs))]


class ProbeFactory:
    def __init__(self, pcfg):
        self.pcfg = pcfg
        self.alpha_cache = {}

    def fit_predict(self, kind, key, tr: Samples, te_list, seed):
        """Fit on tr, return [(yhat, chat) for each Samples in te_list]. kind in ridge|mlp|const."""
        xtr_raw = tr.x
        xtr, xte = _standardize(xtr_raw, [t.x for t in te_list])
        cmask = tr.cls >= 0
        outs = []
        if kind == "const":
            maj = np.bincount(tr.cls[cmask]).argmax() if cmask.any() else -1
            return [(np.full(len(t), tr.y.mean()), np.full(len(t), maj)) for t in te_list]
        if kind == "ridge":
            try:
                from sklearn.linear_model import Ridge as RidgeCls, RidgeClassifier as RidgeClfCls
            except ImportError:
                RidgeCls, RidgeClfCls = _NumpyRidge, _NumpyRidgeClassifier
            rc = self.pcfg["models"]["ridge"]
            if key not in self.alpha_cache:
                self.alpha_cache[key] = pick_alpha(xtr, tr.y, tr.ep, rc["alphas"], seed)
            a = self.alpha_cache[key]
            reg = RidgeCls(alpha=a).fit(xtr, tr.y)
            clf = RidgeClfCls(alpha=a).fit(xtr[cmask], tr.cls[cmask]) if cmask.sum() > 0 and len(np.unique(tr.cls[cmask])) > 1 else None
            for x in xte:
                outs.append((reg.predict(x), clf.predict(x) if clf is not None else np.full(len(x), -1)))
            return outs
        if kind == "mlp":
            mc = self.pcfg["models"]["mlp"]
            ym, ys = tr.y.mean(), tr.y.std() + 1e-6
            has_clf = cmask.sum() > 0 and len(np.unique(tr.cls[cmask])) > 1
            try:
                from sklearn.neural_network import MLPClassifier, MLPRegressor
                kw = dict(hidden_layer_sizes=(mc["hidden"],), max_iter=mc["max_iter"], alpha=mc["alpha"],
                          early_stopping=mc["early_stopping"], random_state=seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reg = MLPRegressor(**kw).fit(xtr, (tr.y - ym) / ys)
                    clf = MLPClassifier(**kw).fit(xtr[cmask], tr.cls[cmask]) if has_clf else None
                for x in xte:
                    outs.append((reg.predict(x) * ys + ym, clf.predict(x) if clf is not None else np.full(len(x), -1)))
                return outs
            except ImportError:
                reg_preds = _mlp_fallback(xtr, (tr.y - ym) / ys, xte, mc["hidden"], mc["max_iter"], mc["alpha"], seed, is_clf=False)
                clf_preds = (
                    _mlp_fallback(xtr[cmask], tr.cls[cmask], xte, mc["hidden"], mc["max_iter"], mc["alpha"], seed, is_clf=True)
                    if has_clf else [np.full(len(x), -1) for x in xte]
                )
                return [(rp * ys + ym, cp) for rp, cp in zip(reg_preds, clf_preds)]
        raise ValueError(kind)


# ------------------------------------------------------------------------------ metrics from per-episode sufficient statistics
STAT_COLS = ["n", "sy", "sh", "syy", "shh", "syh", "n_cls", "correct", "correct_pm1"]


def episode_stats(s: Samples, yhat, chat, mask):
    """Rows per episode (for samples with mask): sums needed for every metric, so bootstrap needs no refit."""
    eps = np.unique(s.ep[mask])
    S = np.zeros((len(eps), len(STAT_COLS)))
    G = np.zeros(len(eps), int)
    for i, e in enumerate(eps):
        m = mask & (s.ep == e)
        y, h = s.y[m], yhat[m]
        hasc = s.cls[m] >= 0
        ch = chat[m]
        valid = hasc & (ch >= 0)
        S[i] = [m.sum(), y.sum(), h.sum(), (y * y).sum(), (h * h).sum(), (y * h).sum(), hasc.sum(), ((ch == s.cls[m]) & hasc).sum(),
                ((np.abs(ch - s.cls[m]) <= 1) & valid).sum()]
        G[i] = s.grp[m][0]
    return eps, S, G


def metrics_from_stats(S, G, w, group_ids):
    """S (E,c) stats, G (E,) group, w (E,) episode multiplicities. Returns dict of scalars."""
    Sw = S * w[:, None]
    n, sy, sh, syy, shh, syh = [Sw[:, i].sum() for i in range(6)]
    out = {}
    vy = syy - sy * sy / max(n, 1)
    out["r2_overall"] = 1 - (syy - 2 * syh + shh) / vy if vy > 1e-12 else np.nan
    cov = syh - sy * sh / max(n, 1)
    out["slope"] = cov / vy if vy > 1e-12 else np.nan
    out["acc_cls"] = Sw[:, 7].sum() / Sw[:, 6].sum() if Sw[:, 6].sum() > 0 else np.nan
    out["acc_cls_pm1"] = Sw[:, 8].sum() / Sw[:, 6].sum() if Sw[:, 6].sum() > 0 else np.nan
    sse_c, sst_c, bias, gm_y, gm_h = 0.0, 0.0, {}, [], []
    for g in group_ids:
        m = G == g
        if not m.any() or Sw[m, 0].sum() == 0:
            continue
        ng, sgy, sgh, sgyy, sgshh, sgyh = [Sw[m][:, i].sum() for i in range(6)]
        # within-group R2: group means of y and of y_hat are removed first (bias is reported separately in bias_by_group)
        sst_c += sgyy - sgy * sgy / ng
        sse_c += (sgyy - sgy * sgy / ng) - 2 * (sgyh - sgy * sgh / ng) + (sgshh - sgh * sgh / ng)
        bias[int(g)] = (sgh - sgy) / ng
        gm_y.append(sgy / ng)
        gm_h.append(sgh / ng)
    out["r2_within_group"] = float(1 - sse_c / sst_c) if sst_c > 1e-12 else np.nan
    out["bias_by_group"] = bias
    if len(gm_y) >= 2 and np.ptp(gm_y) > 1e-9:
        out["slope_group_means"] = float(np.polyfit(gm_y, gm_h, 1)[0])
    else:
        out["slope_group_means"] = np.nan
    return out


def bootstrap_metrics(S, G, group_ids, n_boot, seed):
    """Cluster bootstrap over episodes, resampling within each group. Returns {metric: (lo, hi)} (2.5/97.5 percentiles)."""
    rng = np.random.RandomState(seed)
    E = len(G)
    draws = {k: [] for k in ("r2_overall", "slope", "acc_cls", "acc_cls_pm1", "r2_within_group", "slope_group_means")}
    idx_by_g = {g: np.where(G == g)[0] for g in group_ids}
    for _ in range(n_boot):
        w = np.zeros(E)
        for g, idx in idx_by_g.items():
            if len(idx):
                np.add.at(w, rng.choice(idx, len(idx), replace=True), 1)
        m = metrics_from_stats(S, G, w, group_ids)
        for k in draws:
            draws[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
            for k, v in draws.items()}


def summarize(s: Samples, yhat, chat, mask, group_ids, n_boot, seed):
    eps, S, G = episode_stats(s, yhat, chat, mask)
    pt = metrics_from_stats(S, G, np.ones(len(G)), group_ids)
    ci = bootstrap_metrics(S, G, group_ids, n_boot, seed) if n_boot > 0 else {}
    pt["ci"] = ci
    pt["n_episodes"] = int(len(G))
    return pt


# ------------------------------------------------------------------------------ protocol driver
def run_protocol(protocol, ptype_targets, samples, ep_ids, ep_grp, pcfg, kind, pool_key, seed, permute=False, train_gids=None):
    """samples: {type: Samples}. ptype_targets: types to evaluate. Returns {type: (yhat, chat)} aligned with samples[type].
    permute: shuffle labels across episodes (episode-level label permutation) in the TRAINING data only."""
    factory = run_protocol.factory.setdefault(pool_key + kind, ProbeFactory(pcfg))
    rng = np.random.RandomState(seed + 1000)
    if protocol == "logo":
        fold = logo_folds(ep_ids, ep_grp)
    else:
        fold = strat_folds(ep_ids, ep_grp, pcfg["n_folds"], seed)
    preds = {t: (np.full(len(samples[t]), np.nan), np.full(len(samples[t]), -1)) for t in ptype_targets}
    eps_of_fold = {f: np.array([e for e, ff in fold.items() if ff == f]) for f in set(fold.values())}
    for f, test_eps in eps_of_fold.items():
        for t in ptype_targets:
            s = samples[t]
            te_m = np.isin(s.ep, test_eps)
            tr_m = ~te_m
            if protocol in ("strat_cv", "logo"):
                tr = s.subset(tr_m)
            elif protocol == "gt_transfer":
                g = samples["gt"]
                tr = g.subset(~np.isin(g.ep, test_eps))
            elif protocol == "heldout_size":
                g = samples["gt"]
                tr = g.subset(~np.isin(g.ep, test_eps) & np.isin(g.grp, list(train_gids)))
            elif protocol == "upper":
                parts = [samples[n].subset(~np.isin(samples[n].ep, test_eps)) for n in ("gt", "tf1", "ol") if n in samples]
                tr = concat_samples(parts)
            else:
                raise ValueError(protocol)
            if permute:
                tr = _permute_labels(tr, rng)
            if len(tr) == 0 or te_m.sum() == 0:
                continue
            key = (protocol, t if protocol in ("strat_cv", "logo") else "gt", pool_key, kind, "perm" if permute else "real")
            yh, ch = factory.fit_predict(kind, key, tr, [s.subset(te_m)], seed)[0]
            preds[t][0][te_m] = yh
            preds[t][1][te_m] = ch
    return preds


run_protocol.factory = {}


def _permute_labels(tr: Samples, rng):
    """Shuffle (y, cls) sequences between episodes with the same number of frames (episode-level permutation)."""
    eps = np.unique(tr.ep)
    perm = eps.copy()
    rng.shuffle(perm)
    y, cls = tr.y.copy(), tr.cls.copy()
    for e, pe in zip(eps, perm):
        a, b = np.where(tr.ep == e)[0], np.where(tr.ep == pe)[0]
        n = min(len(a), len(b))
        # align by frame index k
        ka, kb = tr.k[a], tr.k[b]
        common = np.intersect1d(ka, kb)
        for c in common:
            y[a[ka == c]] = tr.y[b[kb == c]]
            cls[a[ka == c]] = tr.cls[b[kb == c]]
    return Samples(tr.x, tr.ep, tr.k, tr.grp, cls, y)
