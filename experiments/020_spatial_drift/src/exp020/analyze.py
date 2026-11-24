"""CPU analysis: extraction arrays -> size-curve slopes S_k with episode-cluster bootstrap CIs, calibration validity (C1, C2, C3), regions and signed score changes,
H020-a / H020-b mechanical verdicts, H020-c labels, outcome-table branch labels, seed sd of condition (b). No interpretation anywhere (`interpretation: null`)."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json, HORIZON, K_FRAMES, P_TOK
from . import metrics as MT
from . import calib as CB
from . import verdict as V

WARN_OFF = warnings.catch_warnings
ALL_MODES = ["ol_feedback", "ol_reset", "tf1", "noise", "persistence"]


# ------------------------------------------------------------------------------------------------ info
def build_info(cfg, cfg2, rows_eval, real_area, cov, fold, tau):
    levels = list(cfg["levels"])
    lidx = np.array([levels.index(r["level"]) for r in rows_eval], dtype=np.int64)
    th = cfg["regions"]["cov_threshold"]
    ratio = cfg2["data_impl"]["area_ratio"]
    E = len(rows_eval)
    labels = np.zeros((E, HORIZON, P_TOK), np.int8)
    sdv = np.zeros((E, HORIZON, P_TOK), np.float32)
    for e in range(E):
        for k in range(HORIZON):
            c = np.asarray(cov[e, k + 1], np.float64)
            labels[e, k] = MT.region_labels(c, ratio[levels[lidx[e]]], th)
            sdv[e, k] = MT.signed_distance(c, th)
    ind_idx = np.where(lidx == levels.index("ind"))[0]
    vi = cfg["verdict_impl"]
    ctrl = {}
    for g, lvls in (("large", vi["h020b_large_levels"]), ("small", vi["h020b_small_levels"])):
        a = np.zeros((len(ind_idx), len(lvls), HORIZON, P_TOK), np.int8)
        for j, e in enumerate(ind_idx):
            for q, lv in enumerate(lvls):
                for k in range(HORIZON):
                    a[j, q, k] = MT.region_labels(np.asarray(cov[e, k + 1], np.float64), ratio[lv], th)        # FAKE boundary: the comparison level's nominal ratio on an ind cloth
        ctrl[g] = a
    return {"levels": levels, "lidx": lidx, "ind_idx": ind_idx, "ctrl_labels": ctrl, "real_area": np.asarray(real_area, np.float64), "cov": cov, "fold": np.asarray(fold), "ratio": ratio, "tau": tau,
            "labels": labels, "sd": sdv, "n_per_level": [int((lidx == l).sum()) for l in range(len(levels))]}


# ------------------------------------------------------------------------------------------------ size curves
def size_block(pred, real12, info, idx_list, min_levels, thr_drop):
    L = len(info["levels"])
    sc = MT.size_curve(pred, real12, info["lidx"], L, idx_list, min_levels)
    S = sc["point"]
    ci = [MT.ci(sc["boot"][:, k], 0.05) for k in range(HORIZON)] if sc["boot"] is not None else None
    drop_boot = sc["boot"][:, 0] - sc["boot"][:, HORIZON - 1] if sc["boot"] is not None else None
    drop = float(S[0] - S[HORIZON - 1]) if np.isfinite(S[0]) and np.isfinite(S[HORIZON - 1]) else None
    dci = MT.ci(drop_boot, 0.05) if drop_boot is not None else {"lo": None, "hi": None}
    pm = MT.level_means(pred, info["lidx"], L)
    rm = MT.level_means(real12, info["lidx"], L)
    return {"S": S.tolist(), "S_ci95": ci, "n_excluded_levels": sc["n_excluded_point"].tolist(), "n_excluded_levels_boot_mean": (sc["n_excluded_boot_mean"].tolist() if sc["n_excluded_boot_mean"] is not None else None),
            "drop_S1_minus_S12": drop, "drop_ci95": dci, "monotone_increases_gt_tol": MT.monotone_violations(S, 0.02),
            "level_mean_area": {l: pm[i].tolist() for i, l in enumerate(info["levels"])}, "level_mean_real_area": {l: rm[i].tolist() for i, l in enumerate(info["levels"])}}


def ratio_to_ind(pred, real12, info, idx_list, band):
    """Per level A/A_ind at k=12 with episode bootstrap CI and the H020-c label (descriptive)."""
    levels, lidx = info["levels"], info["lidx"]
    L = len(levels)
    ii = levels.index("ind")
    pm = MT.level_means(pred, lidx, L)[:, HORIZON - 1]
    rm = MT.level_means(real12, lidx, L)[:, HORIZON - 1]
    bp = MT.boot_level_means(pred, idx_list)[:, :, HORIZON - 1]
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, l in enumerate(levels):
            r = pm[i] / pm[ii]
            rr = rm[i] / rm[ii]
            lab = "reference" if l == "ind" else V.h020c_label(float(r), float(rr), band)
            out[l] = {"ratio": float(r) if np.isfinite(r) else None, "real_ratio": float(rr) if np.isfinite(rr) else None, "ci95": MT.ci(bp[:, i] / bp[:, ii], 0.05), "label": lab}
    return out


# ------------------------------------------------------------------------------------------------ calibration
def calibration_block(arrs, readout, info, cfg):
    crit = cfg["criteria"]
    lidx, L = info["lidx"], len(info["levels"])
    read = np.asarray(arrs["area__%s__real" % readout], float)[:, 1:K_FRAMES]
    real = info["real_area"][:, 1:K_FRAMES]
    rl = MT.level_means(read, lidx, L).mean(1)
    gl = MT.level_means(real, lidx, L).mean(1)
    c1 = MT.c1_eval(rl, gl, crit["c1_band"], cfg["verdict_impl"]["min_levels_for_slope"])
    c1["per_k_slope"] = MT.slopes(MT.level_means(read, lidx, L).T, MT.level_means(real, lidx, L).T, cfg["verdict_impl"]["min_levels_for_slope"])[0].tolist()
    if "cal__dA_true" in arrs and ("cal__A0__%s" % readout) in arrs:
        cc = cfg["calibration"]
        cal = CB.evaluate_cal(arrs["cal__A0__%s" % readout], arrs["cal__A_c2__%s" % readout], arrs["cal__A_c3__%s" % readout], arrs["cal__dA_true"], np.asarray(arrs["cal__level"]).astype(str),
                              arrs["cal__k"], crit, [cc["erase_level"], cc["fill_level"]])
        cal["n_replaced_total"] = int(np.asarray(arrs["cal__n_replaced"]).sum())
    else:
        cal = {"c2": {}, "c3": {}, "c2_pass": False, "c3_pass": False, "note": "no calibration arrays"}
    return {"c1": c1, "c2": cal["c2"], "c3": cal["c3"], "c1_pass": c1["pass"], "c2_pass": cal["c2_pass"], "c3_pass": cal["c3_pass"], "valid": bool(c1["pass"] and cal["c2_pass"] and cal["c3_pass"])}


# ------------------------------------------------------------------------------------------------ regions
def boot_mean_ci(x, n, rng, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    b = x[rng.randint(0, len(x), size=(n, len(x)))].mean(1)
    c = MT.ci(b, alpha)
    return {"mean": float(x.mean()), "lo": c["lo"], "hi": c["hi"], "n": int(len(x))}


def q_regions(ex, lab):
    """ex, lab (E,12,196) -> Q (E,4): per-episode mean over frames of the region mean of the signed excess (frames with an empty region are skipped; NaN if never non-empty)."""
    E = lab.shape[0]
    Q = np.full((E, 4), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for r in range(4):
            m = lab == r
            cnt = m.sum(-1)
            mk = np.where(cnt > 0, (ex * m).sum(-1) / np.maximum(cnt, 1), np.nan)
            with WARN_OFF():
                warnings.simplefilter("ignore")
                Q[:, r] = np.nanmean(mk, axis=1)
    return Q


def boot_matched(x_ood, y_ctrl, n, rng, alpha=0.05, return_idx=False):
    """Matched difference = mean(OOD values) - mean(control values pooled over the control columns). x_ood (n_ood,), y_ctrl (n_ind, n_ratio) (NaN allowed).
    Cluster bootstrap: OOD episodes resampled independently; ind episodes resampled as clusters with ALL their ratio columns kept together."""
    x, y = np.asarray(x_ood, float), np.asarray(y_ctrl, float)
    xf = x[np.isfinite(x)]
    if len(xf) == 0 or not np.isfinite(y).any():
        return {"mean_diff": None, "lo": None, "hi": None, "ood_mean": None, "ctrl_mean": None, "n_ood": int(len(xf)), "n_ctrl_episodes": int(np.isfinite(y).any(1).sum())}
    ok = np.isfinite(y).any(1)
    yk = y[ok]
    ix = rng.randint(0, len(xf), size=(n, len(xf)))
    iy = rng.randint(0, len(yk), size=(n, len(yk)))
    bx = xf[ix].mean(1)
    yy = yk[iy]                                                        # (n, n_ind, n_ratio)
    cnt = np.isfinite(yy).sum((1, 2))
    by = np.where(cnt > 0, np.nansum(yy, (1, 2)) / np.maximum(cnt, 1), np.nan)
    c = MT.ci(bx - by, alpha)
    out = {"mean_diff": float(xf.mean() - np.nanmean(yk)), "lo": c["lo"], "hi": c["hi"], "ood_mean": float(xf.mean()), "ctrl_mean": float(np.nanmean(yk)),
           "n_ood": int(len(xf)), "n_ctrl_episodes": int(len(yk))}
    if return_idx:
        out["_iy"] = iy
    return out


def region_block(score_mode, score_real_k, thr_ep, info, cfg, rng):
    """score_mode, score_real_k (E,12,196). Returns dict with level summaries, H020-b differences, signed-distance curves, erase/fill rates."""
    lab, lidx, levels = info["labels"], info["lidx"], info["levels"]
    L = len(levels)
    E = lab.shape[0]
    ex = np.asarray(score_mode, np.float32) - np.asarray(score_real_k, np.float32)
    Q = q_regions(ex, lab)
    by_level = {}
    for i, l in enumerate(levels):
        m = lidx == i
        with WARN_OFF():
            warnings.simplefilter("ignore")
            by_level[l] = {B_: (float(np.nanmean(Q[m, j])) if np.isfinite(Q[m, j]).any() else None) for j, B_ in enumerate(MT.R_NAMES)}
        by_level[l]["n_episodes_with_region"] = {B_: int(np.isfinite(Q[m, j]).sum()) for j, B_ in enumerate(MT.R_NAMES)}
    vi = cfg["verdict_impl"]
    big = np.isin(lidx, [levels.index(l) for l in vi["h020b_large_levels"]])
    small = np.isin(lidx, [levels.index(l) for l in vi["h020b_small_levels"]])
    nb = int(cfg["bootstrap"]["n"])
    D = {"large_D1": boot_mean_ci((Q[:, 0] - Q[:, 1])[big], nb, rng), "large_D3": boot_mean_ci((Q[:, 3] - Q[:, 1])[big], nb, rng), "small_D": boot_mean_ci((Q[:, 2] - Q[:, 3])[small], nb, rng)}
    # signed-distance curves and erase/fill rates
    clip = int(cfg["regions"]["sd_clip"])
    nbins = 2 * clip + 1
    ssum, scnt = np.zeros((L, nbins)), np.zeros((L, nbins))
    er, fi = np.full(E, np.nan), np.full(E, np.nan)
    th = cfg["regions"]["cov_threshold"]
    for e in range(E):
        s, c = MT.sd_curve(ex[e], info["sd"][e], clip)
        ssum[lidx[e]] += s
        scnt[lidx[e]] += c
        a, b = MT.flip_rates(score_mode[e], thr_ep[e], info["cov"][e, 1:K_FRAMES], th)
        with WARN_OFF():
            warnings.simplefilter("ignore")
            er[e], fi[e] = np.nanmean(a), np.nanmean(b)
    with np.errstate(invalid="ignore", divide="ignore"):
        curve = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
    rates = {}
    for i, l in enumerate(levels):
        m = lidx == i
        with WARN_OFF():
            warnings.simplefilter("ignore")
            rates[l] = {"erase_rate": float(np.nanmean(er[m])) if np.isfinite(er[m]).any() else None, "fill_rate": float(np.nanmean(fi[m])) if np.isfinite(fi[m]).any() else None}
    # ---- ID-size control (user-approved 2026-11-24): the same D with a FAKE boundary on ind episodes
    rng2 = np.random.RandomState(int(cfg["bootstrap"]["seed"]))                  # separate stream: the draws of the statistics above are unchanged
    ind = info["ind_idx"]
    matched, empty = {}, {}
    ctrl = {}
    for g in ("large", "small"):
        labs = info["ctrl_labels"][g]
        qs = [q_regions(ex[ind], labs[:, j]) for j in range(labs.shape[1])] if len(ind) else []
        ctrl[g] = np.stack(qs, 1) if qs else np.zeros((0, 0, 4))             # (n_ind, n_ratio, 4)
        names_ = [MT.R_NAMES[r] for r in range(4)]
        emp = {}
        for r in range(4):
            e_ = (labs == r).sum(-1) == 0 if len(ind) else np.zeros((0, 0, HORIZON), bool)           # (n_ind, n_ratio, 12)
            emp[names_[r]] = {"empty_episode_ratio_frames": int(e_.sum()), "total_episode_ratio_frames": int(e_.size),
                              "episodes_never_nonempty": int((e_.all(-1)).sum()) if e_.size else 0}
        empty[g] = emp
    if len(ind):
        matched["large_D1"] = boot_matched((Q[:, 0] - Q[:, 1])[big], ctrl["large"][:, :, 0] - ctrl["large"][:, :, 1], nb, rng2)
        matched["large_D3"] = boot_matched((Q[:, 3] - Q[:, 1])[big], ctrl["large"][:, :, 3] - ctrl["large"][:, :, 1], nb, rng2)
        matched["small_D"] = boot_matched((Q[:, 2] - Q[:, 3])[small], ctrl["small"][:, :, 2] - ctrl["small"][:, :, 3], nb, rng2)
    else:
        matched = {k: {"mean_diff": None, "lo": None, "hi": None, "n_ood": 0, "n_ctrl_episodes": 0} for k in ("large_D1", "large_D3", "small_D")}
    return {"Q_by_level": by_level, "H020b_differences": D, "H020b_matched": matched, "ind_control_empty_pseudo_regions": empty, "signed_distance_curve": {"bins": list(range(-clip, clip + 1)), "mean_excess_by_level": {l: curve[i].tolist() for i, l in enumerate(levels)},
            "count_by_level": {l: scnt[i].tolist() for i, l in enumerate(levels)}}, "erase_fill_rates": rates}


# ------------------------------------------------------------------------------------------------ one model
def analyze_model(arrs, info, cfg, idx_list, rng, tau_ep):
    out = {"readouts": {}, "calibration": {}, "regions": {}}
    real12 = info["real_area"][:, 1:K_FRAMES]
    mv = cfg["verdict_impl"]["min_levels_for_slope"]
    band = cfg["verdict_impl"]["h020c_band"]
    names = [k.split("__")[1] for k in arrs if k.startswith("area__") and k.endswith("__real")]
    for r in names:
        out["calibration"][r] = calibration_block(arrs, r, info, cfg)
        real_r = np.asarray(arrs["area__%s__real" % r], float)
        modes = {}
        for m in ALL_MODES:
            if m == "persistence":
                pred = np.repeat(real_r[:, :1], HORIZON, 1)
            else:
                key = "area__%s__%s" % (r, m)
                if key not in arrs:
                    continue
                pred = np.asarray(arrs[key], float)
            if not np.isfinite(pred).all():
                modes[m] = {"note": "not computed for this readout (NaN)"}
                continue
            blk = size_block(pred, real12, info, idx_list, mv, cfg["criteria"]["slope_drop_min"])
            blk["ratio_to_ind_k12"] = ratio_to_ind(pred, real12, info, idx_list, band)
            modes[m] = blk
        modes["real_tokens"] = size_block(real_r[:, 1:K_FRAMES], real12, info, idx_list, mv, cfg["criteria"]["slope_drop_min"])
        out["readouts"][r] = modes
        if ("score__%s__real" % r) in arrs:
            sreal = np.asarray(arrs["score__%s__real" % r], np.float32)
            out["regions"][r] = {}
            for m in ALL_MODES:
                if m == "persistence":
                    sm = np.repeat(sreal[:, :1], HORIZON, 1)
                else:
                    sm = np.asarray(arrs["score__%s__%s" % (r, m)], np.float32)
                out["regions"][r][m] = region_block(sm, sreal[:, 1:K_FRAMES], tau_ep[r], info, cfg, rng)
    return out


# ------------------------------------------------------------------------------------------------ verdict assembly
def verdict_bundle(cfg, res, cond, mode, counted, n_seeds_required=3):
    """Mechanical verdicts for one condition/mode and one choice of the counted readouts."""
    crit = cfg["criteria"]
    seeds = sorted(res["models"][cond], key=int)
    valid = [k for k, r in counted.items() if seeds and all(res["models"][cond][s]["calibration"].get(r, {}).get("valid") for s in seeds)]
    pa, pb = {}, {}
    for s in seeds:
        mdl = res["models"][cond][s]
        pa[s], pb[s] = {}, {}
        for k, r in counted.items():
            blk = mdl["readouts"].get(r, {}).get(mode, {})
            d, ci = blk.get("drop_S1_minus_S12"), blk.get("drop_ci95", {}) or {}
            pa[s][k] = {"drop": d, "ci_lo": ci.get("lo")}
            rg = mdl["regions"].get(r, {}).get(mode)
            if rg is not None:
                pb[s][k] = dict(rg["H020b_differences"], matched=rg["H020b_matched"])
    ha = V.h020a(valid, pa, crit, n_seeds_required)
    hb = V.h020b(valid, pb, n_seeds_required)
    hc = {}
    for k, r in counted.items():
        hc[k] = {s: {l: v["label"] for l, v in res["models"][cond][s]["readouts"].get(r, {}).get(mode, {}).get("ratio_to_ind_k12", {}).items()} for s in seeds}
    drop_ok = {}
    for k, r in counted.items():
        ok = bool(seeds)
        for s in seeds:
            v = pa[s][k]
            ok &= bool(v["drop"] is not None and v["ci_lo"] is not None and v["drop"] >= crit["slope_drop_min"] and v["ci_lo"] > 0)
        drop_ok[k] = ok
    rd_c3_fail = any(not res["models"][cond][s]["calibration"].get(counted["RD"], {}).get("c3_pass", True) for s in seeds)
    br = V.outcome_branches(len(valid), int(crit["min_valid_readouts"]), ha, hb, drop_ok, rd_c3_fail)
    return {"condition": cond, "mode": mode, "counted_readouts": counted, "valid_readouts": valid, "H020-a": ha, "H020-b": hb, "H020-c_labels_k12": hc, "drop_criterion_met_ignoring_validity": drop_ok,
            "RD_failed_C3_in_some_seed": bool(rd_c3_fail), "branch": br, "interpretation": None}


def seed_sd(cfg, res, cond):
    out = {}
    seeds = sorted(res["models"][cond], key=int)
    for r in next(iter(res["models"][cond].values()))["readouts"]:
        out[r] = {}
        for m in ALL_MODES + ["real_tokens"]:
            vals = {}
            for q, k in (("S1", 0), ("S12", HORIZON - 1)):
                vals[q] = [res["models"][cond][s]["readouts"][r].get(m, {}).get("S", [None] * HORIZON)[k] for s in seeds]
            vals["drop"] = [res["models"][cond][s]["readouts"][r].get(m, {}).get("drop_S1_minus_S12") for s in seeds]
            row = {}
            for q, v in vals.items():
                f = np.array([x for x in v if x is not None], float)
                row[q] = {"per_seed": v, "sd_ddof1": float(f.std(ddof=1)) if len(f) > 1 else None, "sd_ddof0": float(f.std(ddof=0)) if len(f) > 0 else None, "mean": float(f.mean()) if len(f) else None}
            out[r][m] = row
    return out


# ------------------------------------------------------------------------------------------------ core
def analyze_core(cfg, arrs_by_model, info, log_fn=log):
    """arrs_by_model: {(cond, seed): arrays dict (npz-like)}. Returns the results dict (no pilot gating)."""
    rng = np.random.RandomState(int(cfg["bootstrap"]["seed"]))
    idx_list = MT.boot_indices(info["lidx"], len(info["levels"]), int(cfg["bootstrap"]["n"]), rng)
    res = {"models": {}, "interpretation": None}
    for (cond, seed), arrs in sorted(arrs_by_model.items()):
        tau_ep = {}
        for r in ("rp_all9", "rp_ind", "rk"):
            t = info["tau"].get(r)
            tau_ep[r] = np.full(len(info["lidx"]), 0.5) if r == "rk" else (np.asarray(t, float)[1 - info["fold"]] if (t is not None and len(t) == 2) else np.full(len(info["lidx"]), (t[0] if t else 0.0)))
        log_fn("analyze %s s%s" % (cond, seed))
        res["models"].setdefault(cond, {})[str(seed)] = analyze_model(arrs, info, cfg, idx_list, rng, tau_ep)
    conds = sorted(res["models"])
    res["seed_sd"] = {c: seed_sd(cfg, res, c) for c in conds if len(res["models"][c]) > 1}
    return res


def completeness(cfg, info, res):
    """Reasons that make a final verdict impossible (smaller evaluation set / missing models). Empty list = complete."""
    why = []
    need = int(cfg["eval_episodes_per_level"])
    short = {l: n for l, n in zip(info["levels"], info["n_per_level"]) if n < need}
    if short:
        why.append("evaluation set smaller than %d episodes per level: %s" % (need, short))
    for c in cfg["conditions"]:
        have = sorted(res["models"].get(c, {}), key=int)
        if have != [str(s) for s in cfg["train_seeds"]]:
            why.append("condition %s has seeds %s, needs %s" % (c, have, cfg["train_seeds"]))
    return why


def finalize(cfg, res, info, smoke):
    """Verdicts + pilot gating. pilot: true -> the verdicts are stored under `pilot_verdicts` and `verdicts_main` is null (a pilot/smoke run never presents a final verdict)."""
    counted = B.counted_readouts(cfg)
    why = completeness(cfg, info, res)
    primary_cond, mode1, mode2 = cfg["conditions"][0], cfg["modes"]["primary"], cfg["modes"]["secondary"]
    other_rp = dict(counted, RP="rp_" + ("ind" if cfg["readout_impl"]["judged_rp_version"] == "all9" else "all9"))
    v = {"completeness_problems": why, "primary": None, "secondary_mode": None, "exploratory_condition_b": None, "sensitivity_other_rp_version": None}
    if primary_cond in res["models"]:
        v["primary"] = verdict_bundle(cfg, res, primary_cond, mode1, counted)
        v["secondary_mode"] = verdict_bundle(cfg, res, primary_cond, mode2, counted)
        v["sensitivity_other_rp_version"] = verdict_bundle(cfg, res, primary_cond, mode1, other_rp)
    if len(cfg["conditions"]) > 1 and cfg["conditions"][1] in res["models"]:
        v["exploratory_condition_b"] = verdict_bundle(cfg, res, cfg["conditions"][1], mode1, counted)
    if why:             # incomplete evaluation: every status is forced to not_evaluable
        for key in ("primary", "secondary_mode", "exploratory_condition_b", "sensitivity_other_rp_version"):
            b = v.get(key)
            if b:
                for h in ("H020-a", "H020-b"):
                    b[h]["status"], b[h]["criterion_met"] = V.NA, None
                    b[h]["reasons"] = list(b[h].get("reasons", [])) + ["incomplete run: " + "; ".join(why)]
    res["verdict_definition"] = {"primary_condition": primary_cond, "primary_mode": mode1, "judged_rp_version": cfg["readout_impl"]["judged_rp_version"], "counted_readouts": counted,
                                 "validity_rule": "a readout is valid for a condition if C1, C2 and C3 pass in every seed of that condition", "pilot": bool(cfg["pilot"]), "smoke": bool(smoke)}
    if cfg["pilot"] or smoke:
        res["verdicts_main"] = None
        res["pilot_verdicts"] = v
        res["verdict_note"] = "pilot: true (or smoke) in config: mechanical labels are stored under pilot_verdicts and must not be presented as the main result"
    else:
        res["verdicts_main"] = v
        res["pilot_verdicts"] = None
    res["interpretation"] = None
    return res


# ------------------------------------------------------------------------------------------------ stage
def load_info(cfg, cfg2, paths, smoke, eval_idx):
    td = B.tokens_dir(paths)
    rows = read_json(td / "episodes.json")
    mf = np.load(td / "mask_feat.npy", mmap_mode="r")
    cov = np.load(B.cache020_dir(paths, smoke) / "cov.npy", mmap_mode="r")
    meta = read_json(B.cache020_dir(paths, smoke) / "prep_meta.json")
    tau = {"rp_all9": [d["tau"] for d in meta["rp"]["all9"]], "rp_ind": [d["tau"] for d in meta["rp"].get("ind", [{"tau": 0.0}])]}
    fold = B.fold_of(rows)
    ev = np.asarray(eval_idx)
    return build_info(cfg, cfg2, [rows[i] for i in ev], np.asarray(mf[ev, :, 0]), np.asarray(cov[ev]), fold[ev], tau), meta


def run_analyze(cfg, cfg2, paths, smoke):
    od = B.out_dir(paths, smoke) / "extract"
    files = sorted(od.glob("*.npz"))
    if not files:
        raise FileNotFoundError("no extraction files in %s (run: python run.py extract)" % od)
    arrs_by, ev = {}, None
    names = {B.run_name(cfg, c, s): (c, s) for c in cfg["conditions"] for s in cfg["train_seeds"]}
    meta_by = {}
    for f in files:
        if f.stem not in names:
            continue
        d = np.load(f, allow_pickle=False)
        a = {k: d[k] for k in d.files}
        if ev is None:
            ev = a["eval_idx"]
        assert np.array_equal(ev, a["eval_idx"]), "evaluation episode sets differ between models"
        arrs_by[names[f.stem]] = a
        meta_by[f.stem] = read_json(f.with_suffix(".json"))
    info, prep_meta = load_info(cfg, cfg2, paths, smoke, ev)
    res = analyze_core(cfg, arrs_by, info)
    res = finalize(cfg, res, info, smoke)
    res["experiment"] = cfg["name"]
    res["status"] = "pilot/smoke" if (cfg["pilot"] or smoke) else "main"
    res["config_sha256"] = B.config_sha256(cfg)
    res["code_version"] = B.code_version()
    res["n_eval_episodes"] = int(len(ev))
    res["n_per_level"] = dict(zip(info["levels"], info["n_per_level"]))
    res["prep_meta"] = prep_meta
    res["extract_meta"] = meta_by
    res["criteria_used"] = cfg["criteria"]
    res["seeds"] = {"global": cfg["seed"], "bootstrap": cfg["bootstrap"]["seed"], "calibration": cfg["calibration"]["seed"], "train_seeds": cfg["train_seeds"]}
    out = Path(paths["exp"]) / ("results_smoke.json" if smoke else "results.json")
    write_json(res, out)
    log("results written: %s" % out)
    return 0
