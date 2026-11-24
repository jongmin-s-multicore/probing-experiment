"""CPU analysis of 021: per (condition, seed, readout, level, k, arm) relative change of the summed readout area against the real-token area (same definition as 020 C3: sum(A_arm)/sum(A_base) - 1), episode-cluster bootstrap CI
(2000, seed 20, one index draw shared by all cells = paired), patch counts and error-norm shares of B and C, the reproduction check against 020, and the mechanical verdict of the design doc. interpretation is always null."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json
from . import reference as RF
from exp020 import metrics as MT

VERDICT_LABELS = ["readout_side", "test_side", "unresolved", "not_evaluable"]


def rel_change(a, b):
    """-> (rel or None, n_items). Same rule as 020 metrics.c3_eval (finite pairs only, base sum > 0)."""
    r = MT.c3_eval(a, b, 1.0)
    return r["rel_change"], r["n_items"]


def boot_indices(ns, cfg):
    """One draw per distinct cluster count n (sorted), from RandomState(bootstrap.seed): idx[n] (n_boot, n)."""
    rng = np.random.RandomState(int(cfg["bootstrap"]["seed"]))
    return {int(n): rng.randint(0, int(n), size=(int(cfg["bootstrap"]["n"]), int(n))) for n in sorted(set(int(x) for x in ns))}


def boot_ci(a, b, idx, alpha):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sb = b[idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[idx].sum(1) / sb - 1.0
    return MT.ci(x, alpha)


def cells_of(arrs, cond, seed, cfg, idx_by_n):
    """-> list of cell dicts for all readouts, levels, ks, arms of one model."""
    tol = float(cfg["criteria"]["c3_tol"])
    lv_all, k_all = np.asarray(arrs["cal__level"]).astype(str), np.asarray(arrs["cal__k"])
    arms = ["full", "B_only", "C_only", "perm", "gauss", "own"] + B.scaled_arm_names(cfg)
    out = []
    for ro in B.READOUTS:
        if ("area__%s__base" % ro) not in arrs:
            continue
        for lv in (cfg["calibration"]["erase_level"], cfg["calibration"]["fill_level"]):
            for k in sorted(set(k_all[lv_all == lv].tolist())):
                m = (lv_all == lv) & (k_all == k)
                base = arrs["area__%s__base" % ro][m]
                for arm in arms:
                    a = arrs["area__%s__%s" % (ro, arm)][m]
                    rel, n = rel_change(a, base)
                    ci = boot_ci(a, base, idx_by_n[int(m.sum())], cfg["bootstrap"]["alpha"]) if n > 0 and rel is not None else {"lo": None, "hi": None}
                    out.append({"condition": cond, "seed": int(seed), "readout": ro, "level": lv, "k": int(k), "arm": arm, "rel_change": rel, "ci95_lo": ci["lo"], "ci95_hi": ci["hi"], "n_items": n,
                                "shaken": (None if rel is None else bool(abs(rel) > tol))})
    return out


def share_rows(arrs, cond, seed, cfg):
    lv_all, k_all = np.asarray(arrs["cal__level"]).astype(str), np.asarray(arrs["cal__k"])
    mB, mC, en = np.asarray(arrs["mask_B"]), np.asarray(arrs["mask_C"]), np.asarray(arrs["err_norm"]).astype(np.float64)
    rows = []
    for lv in (cfg["calibration"]["erase_level"], cfg["calibration"]["fill_level"]):
        for k in sorted(set(k_all[lv_all == lv].tolist())):
            m = (lv_all == lv) & (k_all == k)
            tot = en[m].sum()
            rows.append({"condition": cond, "seed": int(seed), "level": lv, "k": int(k), "n_items": int(m.sum()), "mean_patches_B": float(mB[m].sum(1).mean()), "mean_patches_C": float(mC[m].sum(1).mean()),
                         "pooled_share_B_l2": float(en[m][mB[m]].sum() / tot) if tot > 0 else None, "pooled_share_C_l2": float(en[m][mC[m]].sum() / tot) if tot > 0 else None,
                         "pooled_share_B_sq": float((en[m][mB[m]] ** 2).sum() / (en[m] ** 2).sum()) if tot > 0 else None, "pooled_share_C_sq": float((en[m][mC[m]] ** 2).sum() / (en[m] ** 2).sum()) if tot > 0 else None,
                         "mean_item_share_C_l2": float(np.nanmean(arrs["share__share_C_l2"][m])), "mean_item_share_C_sq": float(np.nanmean(arrs["share__share_C_sq"][m]))})
    return rows


def arm_norm_checks(arrs):
    """perm keeps the sum of patch norms of the full error; gauss matches the patch norms (sum compared). Max relative deviation over items."""
    f = np.asarray(arrs["dnorm_sum__full"], float)
    return {"perm_max_rel_dev_norm_sum": float(np.max(np.abs(arrs["dnorm_sum__perm"] / f - 1))), "gauss_max_rel_dev_norm_sum": float(np.max(np.abs(arrs["dnorm_sum__gauss"] / f - 1)))}


def full_rel_map(cells):
    """{(cond, seed, readout, 'level/kN'): (rel, n)} of arm `full` for the reproduction check."""
    return {(c["condition"], c["seed"], c["readout"], "%s/k%d" % (c["level"], c["k"])): (c["rel_change"], c["n_items"]) for c in cells if c["arm"] == "full"}


def verdict(cells, repro, cfg, completeness, smoke=False):
    """Mechanical verdict of the design doc. Cells: condition `verdict.condition`, level a026, k in {8,12}, readouts RD and RK, seeds 0-2 (12 cells). shaken = |rel_change| > c3_tol.
    readout_side: B_only shaken in all 12. test_side: B_only shaken in none AND C_only shaken in all 12. otherwise unresolved. repro failure / incompleteness / missing cell -> not_evaluable. interpretation null."""
    v = cfg["verdict"]
    tol = float(cfg["criteria"]["c3_tol"])
    look = {(c["condition"], c["seed"], c["readout"], c["level"], c["k"], c["arm"]): c for c in cells}
    table, reasons = [], []
    if completeness:
        reasons += ["incomplete: " + "; ".join(completeness)]
    if repro.get("status") != "pass":
        reasons.append("reproduction check status: %s" % repro.get("status"))
    for ro in v["readouts"]:
        for k in v["ks"]:
            for s in v["seeds"]:
                row = {"readout": ro, "k": k, "seed": s}
                for arm in ("B_only", "C_only"):
                    c = look.get((v["condition"], s, B.COUNTED[ro], v["level"], k, arm))
                    row[arm + "_rel_change"] = None if c is None else c["rel_change"]
                    row[arm + "_shaken"] = None if (c is None or c["rel_change"] is None) else bool(abs(c["rel_change"]) > tol)
                table.append(row)
    if any(r["B_only_shaken"] is None or r["C_only_shaken"] is None for r in table):
        reasons.append("a verdict cell is missing or not evaluable")
    nB = sum(1 for r in table if r["B_only_shaken"])
    nC = sum(1 for r in table if r["C_only_shaken"])
    out = {"interpretation": None, "tol": tol, "cells": table, "n_cells": len(table), "n_B_only_shaken": nB, "n_C_only_shaken": nC}
    if reasons:
        out.update({"label": "not_evaluable", "reasons": reasons, "dominant_component": None})
        return out
    n = len(table)
    if nB == n:
        lab = "readout_side"
    elif nB == 0 and nC == n:
        lab = "test_side"
    else:
        lab = "unresolved"
    dom = "B" if nB > nC else ("C" if nC > nB else "tie")
    out.update({"label": lab, "reasons": [], "dominant_component": (dom if lab == "unresolved" else None), "dominant_component_rule": "descriptor for unresolved only: component with more shaken cells (of %d)" % n})
    return out


def finalize(cfg, res, smoke):
    """Pilot gating like 020: pilot true (or smoke) -> verdict only under pilot_verdicts, verdict_main null."""
    v = res.pop("_verdict")
    if cfg["pilot"] or smoke:
        res["verdict_main"], res["pilot_verdict"] = None, v
        res["verdict_note"] = "pilot: true (or smoke) in config: the mechanical label is stored under pilot_verdict and must not be presented as the main result"
    else:
        res["verdict_main"], res["pilot_verdict"] = v, None
    res["interpretation"] = None
    res["status"] = "pilot/smoke" if (cfg["pilot"] or smoke) else "main"
    return res


def analyze_core(cfg, arrs_by, smoke, ref):
    cells, shares, checks, err_eps = [], [], {}, {}
    ns = set()
    for (cond, s), a in arrs_by.items():
        lv, k = np.asarray(a["cal__level"]).astype(str), np.asarray(a["cal__k"])
        for L in set(lv.tolist()):
            for kk in set(k[lv == L].tolist()):
                ns.add(int(((lv == L) & (k == kk)).sum()))
    idx_by_n = boot_indices(ns, cfg)
    for (cond, s) in sorted(arrs_by):
        a = arrs_by[(cond, s)]
        cells += cells_of(a, cond, s, cfg, idx_by_n)
        shares += share_rows(a, cond, s, cfg)
        checks["%s/s%d" % (cond, s)] = arm_norm_checks(a)
        err_eps["%s/s%d" % (cond, s)] = np.asarray(a["cal__err_ep"]).tolist()
    # completeness: 6 models, the same items and donors in every model
    why = []
    want = [(c, int(s)) for c in cfg["conditions"] for s in cfg["train_seeds"]]
    miss = [w for w in want if w not in arrs_by]
    if miss:
        why.append("models missing: %s" % miss)
    n_items = set(len(np.asarray(a["cal__ep"])) for a in arrs_by.values())
    if len(n_items) > 1:
        why.append("item counts differ between models: %s" % sorted(n_items))
    ref_ep = None
    for key, a in sorted(arrs_by.items()):
        cur = (np.asarray(a["cal__ep"]).tolist(), np.asarray(a["cal__err_ep"]).tolist())
        if ref_ep is None:
            ref_ep = cur
        elif cur != ref_ep:
            why.append("items or donors (err_ep) differ between models (%s)" % (key,))
    if not smoke:
        want_n = 2 * int(cfg["calibration"]["n_cal_episodes"]) * len(cfg["calibration"]["ks"])
        if n_items != {want_n}:
            why.append("expected %d items per model, got %s" % (want_n, sorted(n_items)))
    # reproduction check against 020 (main only; the smoke has different item counts)
    if smoke:
        repro = {"status": "not_checked_smoke", "note": "smoke items (2) differ from the 020 C3 items (192); the check is made on the main run only"}
    else:
        repro = RF.check_reproduction(full_rel_map(cells), ref, float(cfg["reproduction"]["tol"]))
    res = {"cells": cells, "error_split_table": shares, "arm_norm_checks": checks, "reproduction_check": repro, "completeness_problems": why,
           "_verdict": verdict(cells, repro, cfg, why, smoke)}
    return res


def run_analyze(cfg, cfg2, paths, smoke):
    od = B.out_dir(paths, smoke) / "extract"
    files = sorted(od.glob("*.npz"))
    if not files:
        raise FileNotFoundError("no extraction files in %s (run: python run.py extract)" % od)
    names = {B.run_name_21(cfg, c, s): (c, s) for c in cfg["conditions"] for s in cfg["train_seeds"]}
    arrs_by, meta_by, sha_by = {}, {}, {}
    for f in files:
        if f.stem not in names:
            continue
        d = np.load(f, allow_pickle=False)
        arrs_by[names[f.stem]] = {k: d[k] for k in d.files}
        meta_by[f.stem] = read_json(f.with_suffix(".json"))
        sha_by[f.name] = B.sha256_file(f)
    ref_p = Path(paths["data021"]) / "ref020_c3.json"
    ref = read_json(ref_p) if ref_p.exists() else None
    if ref is None and not smoke:
        raise FileNotFoundError("data/ref020_c3.json missing (python run.py mkref)")
    res = analyze_core(cfg, arrs_by, smoke, ref)
    res = finalize(cfg, res, smoke)
    cd = B.cache_dir(paths, smoke)
    res.update({"experiment": cfg["name"], "config_sha256": B.config_sha256(cfg), "code_version": B.B20.code_version(B.EXP_DIR), "provenance": B.provenance(),
                "input_files_sha256": sha_by, "reference_020": ({"source_sha256": ref["source_sha256"], "source_path": ref["source_path"]} if ref else None),
                "prep_meta": (read_json(cd / "prep_meta.json") if (cd / "prep_meta.json").exists() else None), "extract_meta": meta_by,
                "criteria_used": cfg["criteria"], "reproduction_tol": cfg["reproduction"]["tol"],
                "seeds": {"global": cfg["seed"], "bootstrap": cfg["bootstrap"]["seed"], "calibration": cfg["calibration"]["seed"], "train_seeds": cfg["train_seeds"],
                          "arms": {k: cfg["arms"][k] for k in ("perm_seed", "gauss_seed", "own_seed")}},
                "bootstrap": {"n": cfg["bootstrap"]["n"], "unit": "episode cluster (24 episodes per level, one item per episode at fixed level and k)", "paired": "same index draw for every cell"},
                "storage": {"per_item_patch_scores": "float16, 3 patch readouts x 11 token sets (base + 10 arms) x items x 196 per model (see extract_meta npz_bytes)"},
                "n_models": len(arrs_by)})
    out = Path(paths["exp"]) / ("results_smoke.json" if smoke else "results.json")
    write_json(res, out)
    log("results written: %s; verdict label %s" % (out, (res["verdict_main"] or res["pilot_verdict"])["label"]))
    return 0
