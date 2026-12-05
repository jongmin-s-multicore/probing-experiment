"""CPU analysis: metrics per rollout file -> size_r2.csv, drift.csv, models_metrics.json; paired-seed verdicts -> results.json (interpretation stays null).
Pure functions (r2_stats, group_slope, verdicts, ...) are unit-tested in selftest with synthetic inputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import anchor as A
from . import base as B
from .base import log, write_json, read_json

STEP_KEYS = ("t1", "t4", "t8")


# ---------------------------------------------------------------------------------------------------------------------- pure metrics
def r2_stats(y, h):
    """R2 with the SST around the mean of THIS set (split), MAE, Pearson. y, h 1-D."""
    y, h = np.asarray(y, np.float64), np.asarray(h, np.float64)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float(((y - h) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 1e-12 else float("nan")
    pr = float(np.corrcoef(y, h)[0, 1]) if y.std() > 1e-12 and h.std() > 1e-12 else float("nan")
    return {"r2": r2, "mae": float(np.abs(y - h).mean()), "pearson": pr}


def group_slope(model_area, real_area, groups, levels, floor=1.0):
    """001 size-curve slope: polyfit of group-mean log(model area) on group-mean log(real area) over the given levels (ideal 1)."""
    mx, my = [], []
    for l in levels:
        m = groups == l
        mx.append(np.mean(np.log(np.maximum(real_area[m], floor))))
        my.append(np.mean(np.log(np.maximum(model_area[m], floor))))
    if len(levels) < 2 or np.ptp(mx) < 1e-9:
        return float("nan")
    return float(np.polyfit(mx, my, 1)[0])


def fit_ridge_predict(Xtr, ytr, Xte_list, cfg2, seed, alphas=None, folds=3):
    from exp002 import directions as D
    al = alphas or cfg2["probe_impl"]["ridge_alphas"]
    g = np.arange(len(Xtr))
    m = D.ridge_fit(Xtr, ytr, g, al, folds, seed)
    return [D.ridge_predict(m, X) for X in Xte_list]


def cv_predict(X, y, cfg, cfg2, k, seed):
    """Out-of-fold ridge predictions, k episode folds."""
    from exp002 import directions as D
    f = D.group_folds(np.arange(len(X)), k, seed)
    out = np.zeros(len(X))
    for j in range(k):
        te = f == j
        out[te] = fit_ridge_predict(X[~te], y[~te], [X[te]], cfg2, seed, cfg["eval"]["ridge_alphas"], cfg["eval"]["inner_folds"])[0]
    return out


def split_masks(roles):
    roles = np.asarray(roles)
    return {"train": roles == "trained", "interp": roles == "interp", "extrap": roles == "extrap", "unseen": (roles == "interp") | (roles == "extrap")}


def window_mean(per_step, steps):
    v = [per_step[s] for s in steps if np.isfinite(per_step[s])]
    return float(np.mean(v)) if v else float("nan")


def probe_table(cfg, cfg2, X_steps, y, roles, fit_kind, enc_fit=None, shuffle=False, seed=0):
    """X_steps (E,H,384) pooled predicted z of the test rows. fit_kind 'transfer': probe fit on encoder tokens of train rows (enc_fit = (Xtr, ytr)), applied to every step.
    'fresh': per step, ridge fit on rows with role 'trained' (labels optionally permuted), predicted for interp/extrap; 'train' split = k-fold out-of-fold.
    Returns {split: {step(1-based): {r2, mae, pearson}}} and per-level mean predictions {step: {level_idx...}} omitted (computed by caller)."""
    E, H, _ = X_steps.shape
    sm = split_masks(roles)
    out = {s: {} for s in sm}
    preds = {}
    tr_h = None
    if fit_kind == "transfer":        # one probe (encoder tokens only), applied to every rollout step
        tr_h = fit_ridge_predict(enc_fit[0], enc_fit[1], [X_steps[:, k] for k in range(H)], cfg2, cfg["eval"]["probe_seed"], cfg["eval"]["ridge_alphas"], cfg["eval"]["inner_folds"])
    for k in range(1, H + 1):
        X = X_steps[:, k - 1]
        if fit_kind == "transfer":
            h = tr_h[k - 1]
        else:
            tr = sm["train"]
            ytr = y[tr].copy()
            if shuffle:
                ytr = np.random.RandomState(seed + k).permutation(ytr)
            h = np.zeros(E)
            h[~tr] = fit_ridge_predict(X[tr], ytr, [X[~tr]], cfg2, cfg["eval"]["probe_seed"], cfg["eval"]["ridge_alphas"], cfg["eval"]["inner_folds"])[0]
            h[tr] = cv_predict(X[tr], ytr, cfg, cfg2, int(cfg["eval"]["fresh_probe"]["folds_for_train_split"]), cfg["eval"]["fresh_probe"]["seed"])
        preds[k] = h
        for s, m in sm.items():
            out[s][k] = r2_stats(y[m], h[m])
    return out, preds


# ---------------------------------------------------------------------------------------------------------------------- verdict rules (pure)
def _paired(M, a, b, key, seeds):
    """list of M[a][s][key] - M[b][s][key] over seeds; None if anything missing/non-finite."""
    out = []
    for s in seeds:
        try:
            va, vb = M[a][s][key], M[b][s][key]
        except KeyError:
            return None
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            return None
        out.append(float(va) - float(vb))
    return out


def _check(d, thr, need, sign_only=False):
    """d: per-seed differences (positive = hypothesised direction). Rule: >= `need` seeds with the same (positive) sign AND mean >= thr (sign_only: mean > 0)."""
    if d is None:
        return None
    pos = sum(1 for x in d if x > 0)
    mean = float(np.mean(d))
    ok = pos >= need and (mean > 0 if sign_only else mean >= thr)
    return {"per_seed": d, "n_positive": pos, "n_negative": sum(1 for x in d if x < 0), "mean": mean, "threshold": thr, "pass": bool(ok)}


def verdicts(cfg, M, ctrl):
    """M[variant][seed] -> metrics dict (keys r2drop_<fit>, r2_t8_<fit>, r2_late_<fit>, slope_dev_t8, z_mse_tf_mean); ctrl[name][seed] -> same keys (random-init controls).
    fit in {transfer, fresh}. Returns {hypothesis: {status, details}} with status criterion_met | criterion_not_met | not_evaluable."""
    th = cfg["eval"]["thresholds"]
    vr = cfg["eval"]["verdict"]
    seeds = list(cfg["train_seeds"])
    need = int(vr["same_sign_required"])
    fits = ("transfer", "fresh")
    out = {}

    def finish(name, parts, extra=None):
        det = {"parts": parts}
        if extra:
            det.update(extra)
        miss = [k for k, v in parts.items() if v is None]
        if miss:
            out[name] = {"status": "not_evaluable", "reason": "missing inputs: %s" % miss, "details": det}
        elif any(isinstance(v, dict) and v.get("threshold") is None and "threshold" in v for v in parts.values()):
            out[name] = {"status": "not_evaluable", "reason": "threshold null", "details": det}
        else:
            ok = all(v["pass"] for v in parts.values())
            out[name] = {"status": "criterion_met" if ok else "criterion_not_met", "details": det}

    def thr_check(d, key, sign_only=False):
        t = th[key]
        if t is None:
            return {"per_seed": d, "threshold": None, "pass": False} if d is not None else None
        return _check(d, float(t), need, sign_only)

    # H017-a
    parts = {}
    for f in fits:
        parts["M0-M3 r2drop (%s)" % f] = thr_check(_paired(M, "M0", "M3", "r2drop_" + f, seeds), "r2_drop_diff")
    cparts = {}
    for f in fits:
        d = _paired(ctrl, "randinit_m0", "randinit_anchor", "r2drop_" + f, seeds)
        c = None if d is None else {"per_seed": d, "mean": float(np.mean(d)), "threshold": th["r2_drop_diff"], "below_threshold": (None if th["r2_drop_diff"] is None else bool(np.mean(d) < th["r2_drop_diff"]))}
        cparts[f] = c
    ctrl_part = None if any(v is None for v in cparts.values()) else {"threshold": th["r2_drop_diff"], "pass": all(v["below_threshold"] for v in cparts.values()) if th["r2_drop_diff"] is not None else False, "by_fit": cparts}
    parts["random-init+anchor control below threshold"] = ctrl_part
    finish("H017-a", parts)
    # H017-b
    parts = {"M2-M2rand r2 t+8 (%s)" % f: thr_check(_paired(M, "M2", "M2-rand", "r2_t8_" + f, seeds), "r2_drop_diff") for f in fits}
    finish("H017-b", parts)
    # H017-c
    parts = {"M3-M3remask r2 late (%s)" % f: thr_check(_paired(M, "M3", "M3-remask", "r2_late_" + f, seeds), "r2_drop_diff") for f in fits}
    parts["slope closer to 1: |s-1| remask minus M3"] = thr_check(_paired(M, "M3-remask", "M3", "slope_dev_t8", seeds), "slope_diff")
    finish("H017-c", parts)
    # H017-d
    parts = {"slope closer to 1: |s-1| M2 minus M3": thr_check(_paired(M, "M2", "M3", "slope_dev_t8", seeds), "slope_diff")}
    for f in fits:
        parts["M2-M3 r2drop sign (%s)" % f] = thr_check(_paired(M, "M2", "M3", "r2drop_" + f, seeds), "r2_drop_diff", sign_only=True)
    finish("H017-d", parts)
    # H017-e
    rel = []
    ok = True
    for s in seeds:
        try:
            z0, z3 = M["M0"][s]["z_mse_tf_mean"], M["M3"][s]["z_mse_tf_mean"]
            rel.append((z3 - z0) / z0)
        except KeyError:
            ok = False
    if not ok or th["z_mse_rel"] is None:
        out["H017-e"] = {"status": "not_evaluable", "reason": "missing inputs" if not ok else "threshold null", "details": {"rel_per_seed": rel}}
    else:
        m = float(np.mean(rel))
        out["H017-e"] = {"status": "criterion_met" if m <= th["z_mse_rel"] else "criterion_not_met", "details": {"rel_per_seed": rel, "mean_rel": m, "threshold": th["z_mse_rel"], "rule": "mean over seeds of (z_mse_tf M3 - M0)/M0 <= threshold"}}
    return out


# ---------------------------------------------------------------------------------------------------------------------- CSV / per-model analysis
def _csv_write(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def analyze_model(cfg, cfg2, R, ctx):
    """R: dict of arrays from a rollout npz (+meta). ctx: precomputed shared inputs. Returns (metrics dict for the verdicts, csv rows size, csv rows drift)."""
    meta = R["meta"]
    var, seed = meta["variant"], int(meta["seed"])
    name = ("ctrl:" + var) if meta.get("control") else var
    H = R["pooled"].shape[1]
    y, roles, levels_of = ctx["y"], ctx["roles"], ctx["level"]
    t_list = list(cfg["eval"]["t_ahead"])
    win = cfg["eval"]["windows"]
    size_rows, drift_rows = [], []
    metrics = {}
    tabs = {}
    for fit in ("transfer", "fresh"):
        tab, preds = probe_table(cfg, cfg2, R["pooled"], y, roles, fit, enc_fit=ctx["enc_fit"], seed=0)
        tabs[fit] = (tab, preds)
        for sp, per in tab.items():
            for k in range(1, H + 1):
                tp = "initial" if k in win["initial"] else ("late" if k in win["late"] else "mid")
                size_rows.append({"model": name, "fit": "exp1_probe" if fit == "transfer" else "new_rollout", "probe": "linear_pooled", "level": "ALL", "split": sp, "timepoint": tp,
                                  "t_ahead": k, "seed": seed, **per[k]})
        for lv in ctx["levels"]:
            m = levels_of == lv
            for k in t_list:
                h = preds[k][m]
                size_rows.append({"model": name, "fit": "exp1_probe" if fit == "transfer" else "new_rollout", "probe": "linear_pooled", "level": lv, "split": "level", "timepoint": "", "t_ahead": k,
                                  "seed": seed, "r2": float("nan"), "mae": float(np.abs(y[m] - h).mean()), "pearson": float("nan")})
        ex = tab["extrap"]
        metrics["r2_t1_" + fit], metrics["r2_t8_" + fit] = ex[1]["r2"], ex[8]["r2"]
        metrics["r2drop_" + fit] = ex[1]["r2"] - ex[8]["r2"]
        metrics["r2_late_" + fit] = window_mean({k: ex[k]["r2"] for k in ex}, win["late"])
        metrics["r2_initial_" + fit] = window_mean({k: ex[k]["r2"] for k in ex}, win["initial"])
    # label-shuffle control (fresh probe)
    tab, _ = probe_table(cfg, cfg2, R["pooled"], y, roles, "fresh", shuffle=True, seed=cfg["eval"]["label_shuffle_seed"])
    metrics["label_shuffle_r2_extrap_t8"] = tab["extrap"][8]["r2"]
    for k in t_list:
        size_rows.append({"model": name + ":label_shuffle", "fit": "new_rollout", "probe": "linear_pooled", "level": "ALL", "split": "extrap", "timepoint": "", "t_ahead": k, "seed": seed, **tab["extrap"][k]})
    # decoded mask area (metric B)
    ma = R["mask_pred"][:, :, 0]
    real = ctx["real_area"]                                   # (E,13)
    sl_levels = [l for l in ctx["levels"] if ctx["role_of_level"][l] == cfg["eval"]["slope_levels_primary"]] if cfg["eval"]["slope_levels_primary"] in ("extrap", "interp") else ctx["levels"]
    zt, zr = R["z_mse_tf"], R["z_mse_roll"]
    anc = ctx.get("anchor_err")
    hull = None
    if R.get("pos") is not None:
        hull = np.array([[A.hull_area(R["pos"][e, k]) / max(A.hull_area(R["pos"][e, 0]), 1e-12) for k in range(H + 1)] for e in range(len(y))])
    for k in range(1, H + 1):
        sl = group_slope(ma[:, k - 1], real[:, k], levels_of, sl_levels, cfg["eval"]["mask_area"]["px_floor"])
        sl9 = group_slope(ma[:, k - 1], real[:, k], levels_of, ctx["levels"], cfg["eval"]["mask_area"]["px_floor"])
        if k == 8:
            metrics["slope_t8"], metrics["slope_dev_t8"], metrics["slope9_t8"] = sl, abs(sl - 1.0), sl9
        for lv in ctx["levels"]:
            m = levels_of == lv
            ratio_ep = ma[m, k - 1] / np.maximum(real[m, k], 1.0)
            ae = None
            if R.get("pos") is not None and ctx.get("gt_pos") is not None:
                d = np.sqrt(((R["pos"][m, k] - ctx["gt_pos"][m, k]) ** 2).sum(-1)).mean(1) / ctx["size_c"][m]
                ae = float(d.mean())
            drift_rows.append({"model": name, "level": lv, "split": ctx["role_of_level"][lv], "t_ahead": k, "seed": seed, "drift": float(ratio_ep.mean() - 1.0), "area_ratio_mean_of_ratios": float(ratio_ep.mean()),
                               "area_ratio_of_means": float(ma[m, k - 1].mean() / max(real[m, k].mean(), 1.0)), "anchor_err": ae, "hull_ratio": (float(hull[m, k].mean()) if hull is not None else None),
                               "z_mse_tf": float(zt[m, k - 1].mean()), "z_mse_roll": float(zr[m, k - 1].mean()), "slope_all_levels": sl9 if lv == ctx["levels"][0] else None})
    metrics["z_mse_tf_mean"] = float(zt.mean())
    metrics["z_mse_roll_t1"] = float(zr[:, 0].mean())
    metrics["decoded_area_ratio_extrap_t8"] = float(np.mean([r["area_ratio_mean_of_ratios"] for r in drift_rows if r["split"] == "extrap" and r["t_ahead"] == 8]))
    if R.get("pos") is not None and ctx.get("gt_pos") is not None:
        a = [r["anchor_err"] for r in drift_rows if r["split"] == "extrap" and r["t_ahead"] == 8 and r["anchor_err"] is not None]
        metrics["anchor_err_extrap_t8"] = float(np.mean(a)) if a else None
    metrics["n_empty_masks"] = int(meta.get("n_empty_masks", 0))
    return {"name": name, "variant": var, "seed": seed, "control": bool(meta.get("control")), "metrics": metrics}, size_rows, drift_rows


def load_rollout(path):
    z = np.load(path, allow_pickle=False)
    R = {k: z[k] for k in z.files if k != "meta_json"}
    R["meta"] = json.loads(str(z["meta_json"]))
    if "pos" not in R:
        R["pos"] = None
    return R


def make_ctx(cfg, cfg2, paths):
    from exp002 import cache as CA
    from .data import TrackStore
    C = CA.load({"cache": paths["cache002"]})
    rows = C["rows"]
    tr = [i for i, r in enumerate(rows) if r["part"] == "train"]
    te = [i for i, r in enumerate(rows) if r["part"] == "test"]
    lab = np.array([r["nominal_log_area"] for r in rows])
    levels = list(cfg2["data"]["levels"])
    from exp002.data import level_roles
    rl = level_roles(cfg2)
    role_of_level = {l: rl[l] for l in levels}
    frames_all = list(range(0, 12))
    pooled = [np.asarray(C["tokens_dino"][tr[i:i + 50]][:, frames_all], np.float32).mean(2) for i in range(0, len(tr), 50)]      # chunked: the full float32 copy would be 3 GB
    Xtr = np.concatenate(pooled).reshape(len(tr) * len(frames_all), -1)
    ytr = np.repeat(lab[tr][:, None], len(frames_all), 1).reshape(-1)
    ctx = {"y": lab[te], "roles": np.array([rows[i]["role"] for i in te]), "level": np.array([rows[i]["level"] for i in te]), "levels": levels, "role_of_level": role_of_level,
           "enc_fit": (Xtr, ytr), "real_area": np.asarray(C["mask_feat"][te])[:, :, 0], "test_rows": te, "rows": [rows[i] for i in te]}
    tdir = Path(paths["cache017"]) / "tracks"
    if (tdir / "DONE").exists():
        st = TrackStore(tdir)
        idx = [st.row("%s/%s" % (rows[i]["split"], rows[i]["name"])) for i in te]
        macro = list(range(0, 65, 5))
        ctx["gt_pos"] = np.asarray(st.pos)[idx][:, macro]
        ctx["size_c"] = np.array([A.cloth_size(float(st.area0[i])) for i in idx])
    return ctx, C


def baseline_mask_hull(cfg, cfg2, ctx, H=12):
    """No-learning baseline (control): ridge from [log real mask area, log anchor hull area of the tracker anchors] at frame k, fit on 'trained' test rows -> R2 per split."""
    y, roles = ctx["y"], ctx["roles"]
    sm = split_masks(roles)
    out = {}
    for k in range(1, H + 1):
        f = [np.log(np.maximum(ctx["real_area"][:, k], 1.0))]
        if ctx.get("gt_pos") is not None:
            f.append(np.log(np.maximum(np.array([A.hull_area(p) for p in ctx["gt_pos"][:, k]]), 1e-9)))
        X = np.stack(f, 1)
        h = np.zeros(len(y))
        tr = sm["train"]
        h[~tr] = fit_ridge_predict(X[tr], y[tr], [X[~tr]], cfg2, cfg["eval"]["probe_seed"], cfg["eval"]["ridge_alphas"], 1)[0]
        h[tr] = cv_predict(X[tr], y[tr], cfg, cfg2, 5, cfg["eval"]["fresh_probe"]["seed"])
        out[k] = {s: r2_stats(y[m], h[m]) for s, m in sm.items()}
    return out


def analyze(cfg, cfg2, paths, args):
    res_dir = Path(paths["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    ctx, C = make_ctx(cfg, cfg2, paths)
    files = sorted((Path(paths["cache017"]) / "rollouts").glob("*.npz"))
    size_rows, drift_rows, models = [], [], []
    for f in files:
        R = load_rollout(f)
        if R["meta"].get("smoke"):
            log("skip smoke rollout %s" % f.name)
            continue
        mm, s, d = analyze_model(cfg, cfg2, R, ctx)
        mm["tag"] = R["meta"]["tag"]
        mm["pilot"] = bool(R["meta"].get("pilot"))
        models.append(mm)
        size_rows += s
        drift_rows += d
        pr = res_dir / "predictions"
        pr.mkdir(exist_ok=True)
        np.savez_compressed(pr / (R["meta"]["tag"] + "_anchors.npz"), **{k: R[k] for k in ("pos", "pos_tf", "z_mse_tf", "z_mse_roll") if k in R and R[k] is not None})
        log("analyzed %s" % f.name)
    base = baseline_mask_hull(cfg, cfg2, ctx)
    for k, per in base.items():
        for sp, v in per.items():
            size_rows.append({"model": "baseline_mask_hull", "fit": "no_learning_ridge", "probe": "ridge_2feat", "level": "ALL", "split": sp, "timepoint": "", "t_ahead": k, "seed": -1, **v})
    f1 = ["model", "fit", "probe", "level", "split", "timepoint", "t_ahead", "seed", "r2", "mae", "pearson"]
    _csv_write(res_dir / "size_r2.csv", size_rows, f1)
    f2 = ["model", "level", "split", "t_ahead", "seed", "drift", "area_ratio_mean_of_ratios", "area_ratio_of_means", "anchor_err", "hull_ratio", "z_mse_tf", "z_mse_roll", "slope_all_levels"]
    _csv_write(res_dir / "drift.csv", drift_rows, f2)
    write_json({"models": models, "baseline_mask_hull": {str(k): v for k, v in base.items()}}, res_dir / "models_metrics.json")
    log("analyze: %d models, %d size rows, %d drift rows" % (len(models), len(size_rows), len(drift_rows)))
    return 0


def aggregate(cfg, cfg2, paths, args):
    from exp002.common import env_info
    res_dir = Path(paths["results_dir"])
    mm = read_json(res_dir / "models_metrics.json")
    M, ctrl, pilot_any = {}, {}, False
    for m in mm["models"]:
        pilot_any |= bool(m.get("pilot"))
        if m["control"]:
            key = "randinit_m0" if m["variant"] == "M0" else "randinit_anchor"
            ctrl.setdefault(key, {})[m["seed"]] = m["metrics"]
        elif not m.get("pilot"):
            M.setdefault(m["variant"], {})[m["seed"]] = m["metrics"]
    v = verdicts(cfg, M, ctrl)
    cost = read_json(res_dir / "cost.json") if (res_dir / "cost.json").exists() else None
    att = read_json(res_dir / "attempts.json") if (res_dir / "attempts.json").exists() else {}
    out = {"experiment": "017_anchor_spring", "code_version": B.code_version(), "config_sha256": B.config_sha256(cfg), "environment": env_info(),
           "pilot": bool(cfg["pilot"]) or pilot_any, "interpretation": None, "thresholds": cfg["eval"]["thresholds"], "thresholds_note": "provisional; fixed after the Stage 2 pilot and before main-run results (notes/hypotheses.md)",
           "train_seeds": cfg["train_seeds"], "verdicts": v, "per_model": mm["models"], "baseline_mask_hull": mm.get("baseline_mask_hull"), "anchor_module_cost": cost,
           "attempts": att, "stage0_md_present": (res_dir / "STAGE0.md").exists()}
    write_json(out, res_dir / "results.json")
    write_json(out, Path(paths["exp"]) / "results.json")
    for k, x in v.items():
        log("%s: %s" % (k, x["status"]))
    return 0
