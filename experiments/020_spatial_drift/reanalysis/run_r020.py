"""R020: exploratory, post hoc CPU reanalysis of experiment 020 (no verdict, interpretation null).
Reads the stored extraction npz files (read only) and writes results_r020.json, CSV tables and figures into this folder.
Does not touch src/exp020, config.yaml, results.json or analysis/.

  python run_r020.py selftest      synthetic known-answer tests
  python run_r020.py reproduce     verify the loader against results.json (stops with exit 3 if max abs diff > tol)
  python run_r020.py run           reproduce + R1..R4 + advisory rule + figures

Limit (from the plan, recorded before the run): the true area of a predicted token is unknown, so R1 cannot separate readout error from model error;
patch scores of the perturbed tokens were not stored, so the cause of C3 cannot be separated either."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import yaml

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "src"))
from exp020 import metrics as MT  # noqa: E402  (pure numpy; read only import)

LABEL = "exploratory, post hoc, no verdict"
K = 12
LEVELS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]   # config.yaml order = cache order of the 900 test episodes (100 per level)
L = len(LEVELS)
RNAMES = {"rd": "RD", "rp_all9": "RP_all9", "rp_ind": "RP_ind", "rk": "RK"}


# ============================================================================================ small helpers
def load_cfg():
    with open(HERE / "config_r020.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def exp_cfg():
    with open(EXP / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def lidx_default():
    return np.repeat(np.arange(L), 100)


def band_pos(point, lo, hi, band):
    """Descriptive position of a point and its CI against a band (not a verdict)."""
    if point is None or lo is None or hi is None:
        return {"point_in_band": None, "ci_position": "undefined"}
    inside = bool(band[0] <= point <= band[1])
    if lo >= band[0] and hi <= band[1]:
        pos = "ci_inside_band"
    elif hi < band[0] or lo > band[1]:
        pos = "ci_outside_band"
    else:
        pos = "ci_overlaps_band_edge"
    return {"point_in_band": inside, "ci_position": pos}


def pct(x, alpha):
    c = MT.ci(x, alpha)
    return c["lo"], c["hi"]


def fl(x):
    return None if x is None or not np.isfinite(x) else float(x)


# ============================================================================================ loading
def load_real_area(cache_root, cov_rel):
    cov = np.load(Path(cache_root) / cov_rel, mmap_mode="r")
    assert cov.shape[0] >= 1800 and cov.shape[1] == 13, cov.shape
    return np.asarray(cov[900:1800], np.float32).astype(np.float64).sum(-1) * 256.0       # (900,13); prep_meta: cov vs mask_feat max abs diff 0.0 px


def load_model(path):
    """Only the arrays needed (area__*, cal__*, eval_idx): lazy npz, one model at a time."""
    with np.load(path, allow_pickle=False) as d:
        return {k: np.asarray(d[k]) for k in d.files if k.startswith("area__") or k.startswith("cal__") or k == "eval_idx"}


def pred_of(arrs, readout, mode):
    if mode == "real_tokens":
        return np.asarray(arrs["area__%s__real" % readout], float)[:, 1:K + 1]
    if mode == "persistence":
        return np.repeat(np.asarray(arrs["area__%s__real" % readout], float)[:, :1], K, 1)
    return np.asarray(arrs["area__%s__%s" % (readout, mode)], float)


# ============================================================================================ reproduction of results.json
def c1_recompute(arrs, readout, real_area, lidx):
    read = np.asarray(arrs["area__%s__real" % readout], float)[:, 1:K + 1]
    real = real_area[:, 1:K + 1]
    rl = MT.level_means(read, lidx, L).mean(1)
    gl = MT.level_means(real, lidx, L).mean(1)
    ratios = rl / gl
    slope, _ = MT.slopes(rl, gl, 3)
    return ratios, float(slope)


def c2_recompute(arrs, readout):
    lv = np.asarray(arrs["cal__level"]).astype(str)
    A0, A2, dA = (np.asarray(arrs["cal__A0__%s" % readout], float), np.asarray(arrs["cal__A_c2__%s" % readout], float), np.asarray(arrs["cal__dA_true"], float))
    out = {}
    for l in sorted(set(lv.tolist())):
        m = lv == l
        ok = np.isfinite(A2[m] - A0[m]) & np.isfinite(dA[m])
        out[l] = float((A2 - A0)[m][ok].sum() / dA[m][ok].sum())
    return out


def c3_recompute(arrs, readout):
    lv, kk = np.asarray(arrs["cal__level"]).astype(str), np.asarray(arrs["cal__k"])
    A0, A3 = np.asarray(arrs["cal__A0__%s" % readout], float), np.asarray(arrs["cal__A_c3__%s" % readout], float)
    out = {}
    for l in sorted(set(lv.tolist())):
        for k in sorted(set(kk[lv == l].tolist())):
            m = (lv == l) & (kk == k)
            ok = np.isfinite(A3[m]) & np.isfinite(A0[m])
            out["%s/k%d" % (l, k)] = float(A3[m][ok].sum() / A0[m][ok].sum() - 1.0)
    return out


def reproduce_one(arrs, res_model, real_area, lidx, readouts, modes):
    """Max abs difference between this loader's recomputation and a results.json model entry. Returns (max_diff, per-quantity max dict, n_compared)."""
    mx = {"S": 0.0, "C1_ratios": 0.0, "C1_slope": 0.0, "C2_ratio": 0.0, "C3_rel_change": 0.0}
    n = {k: 0 for k in mx}
    real12 = real_area[:, 1:K + 1]
    for r in readouts:
        for m in modes:
            ref = res_model["readouts"][r].get(m, {}).get("S")
            if ref is None:
                continue
            pred = pred_of(arrs, r, m)
            S = MT.size_curve(pred, real12, lidx, L, None, 3)["point"]
            d = np.abs(np.where(np.isfinite(S), S, np.nan) - np.array([np.nan if v is None else v for v in ref], float))
            both_nan = np.isnan(S) & np.array([v is None for v in ref])
            d = np.where(both_nan, 0.0, d)
            mx["S"] = max(mx["S"], float(np.nanmax(d)) if np.isfinite(d).any() else np.inf)
            if np.isnan(d).any():
                mx["S"] = np.inf
            n["S"] += len(ref)
        cal = res_model["calibration"][r]
        ratios, slope = c1_recompute(arrs, r, real_area, lidx)
        mx["C1_ratios"] = max(mx["C1_ratios"], float(np.abs(ratios - np.array(cal["c1"]["ratios"], float)).max()))
        mx["C1_slope"] = max(mx["C1_slope"], abs(slope - cal["c1"]["slope"]))
        n["C1_ratios"] += L
        n["C1_slope"] += 1
        for l, v in c2_recompute(arrs, r).items():
            mx["C2_ratio"] = max(mx["C2_ratio"], abs(v - cal["c2"][l]["ratio"]))
            n["C2_ratio"] += 1
        for key, v in c3_recompute(arrs, r).items():
            mx["C3_rel_change"] = max(mx["C3_rel_change"], abs(v - cal["c3"][key]["rel_change"]))
            n["C3_rel_change"] += 1
    return max(mx.values()), mx, n


# ============================================================================================ bootstrap draws shared across statistics
def make_boot(lidx, n_boot, seed):
    rng = np.random.RandomState(int(seed))
    return MT.boot_indices(lidx, L, int(n_boot), rng)


def boot_level_median(area, idx_list):
    area = np.asarray(area, float)
    B = next(i for i in idx_list if i is not None).shape[0]
    out = np.full((B, len(idx_list), area.shape[1]), np.nan)
    for l, idx in enumerate(idx_list):
        if idx is not None:
            out[:, l] = np.median(area[idx], axis=1)
    return out


def level_median(area, lidx):
    area = np.asarray(area, float)
    return np.stack([np.median(area[lidx == l], axis=0) for l in range(L)])


def slopes_levels(pm, rm, keep=None):
    """pm, rm (..., L, K) level aggregates -> S (..., K) over the kept levels (default all)."""
    sel = np.arange(L) if keep is None else np.asarray(keep)
    s, _ = MT.slopes(np.moveaxis(pm[..., sel, :], -2, -1), np.moveaxis(rm[..., sel, :], -2, -1), 3)
    return s


# ============================================================================================ R1
def r1_rows(preds, real12, lidx, idx_list, br, rm, alpha):
    """preds: {seed: (E,12)}. -> list of dict rows (seed, level, k, ratio, lo, hi) incl. 'mean' over seeds (shared episode draws).
    ratio = level mean predicted area / level mean REAL mask area of the same frame."""
    rows = []
    pt, bt = {}, {}
    for s, p in preds.items():
        pm = MT.level_means(p, lidx, L)
        bp = MT.boot_level_means(p, idx_list)
        with np.errstate(invalid="ignore", divide="ignore"):
            pt[s], bt[s] = pm / rm, bp / br
    pt["mean"] = np.mean([pt[s] for s in preds], 0)
    bt["mean"] = np.mean([bt[s] for s in preds], 0)
    for s in list(preds) + ["mean"]:
        for li in range(L):
            for k in range(K):
                lo, hi = pct(bt[s][:, li, k], alpha)
                rows.append({"seed": s, "level": LEVELS[li], "k": k + 1, "ratio": fl(pt[s][li, k]), "ci_lo": lo, "ci_hi": hi})
    return rows


def advisory_rule(r1_all, rule):
    """r1_all: list of dict rows with condition, readout, mode, seed, level, k, ratio. Rule exactly as written in the plan: ind level, tf1, RD and RK, all k,
    A/A_real in [0.9, 1.1], per seed and condition. Returns every cell, every violating cell and the per (condition, seed) outcome."""
    lo, hi = rule["band"]
    cells = [r for r in r1_all if r["level"] == rule["level"] and r["mode"] == rule["mode"] and r["readout"] in rule["readouts"] and r["seed"] != "mean"]
    viol = [dict(c) for c in cells if c["ratio"] is None or not (lo <= c["ratio"] <= hi)]
    groups = {}
    for c in cells:
        groups.setdefault((c["condition"], int(c["seed"])), []).append(c)
    per = {}
    for g, cs in sorted(groups.items()):
        v = [c for c in cs if c["ratio"] is None or not (lo <= c["ratio"] <= hi)]
        per["%s/s%d" % g] = {"n_cells": len(cs), "n_violating": len(v), "all_in_band": len(v) == 0,
                             "min_ratio": fl(min([c["ratio"] for c in cs if c["ratio"] is not None] or [np.nan])), "max_ratio": fl(max([c["ratio"] for c in cs if c["ratio"] is not None] or [np.nan]))}
    return {"rule": "ind level, tf1, RD and RK, all k=1..12, A/A_real in [%g, %g], per seed and condition (point estimates)" % (lo, hi), "n_cells": len(cells), "n_violating": len(viol),
            "all_in_band": len(viol) == 0 and len(cells) > 0, "per_condition_seed": per, "violating_cells": viol,
            "branch_text_if_all_in_band": "propose a new C3 test (GPU, separate pre-registration and approval)",
            "branch_text_otherwise": "state: the tool does not read even the 1-step ID prediction exactly; new C3 test judged low value; ask the user to decide",
            "branch_outcome_by_rule_text": ("all_in_band" if (len(viol) == 0 and len(cells) > 0) else "not_all_in_band"), "interpretation": None}


# ============================================================================================ R2
def cluster_ratio_ci(num, den, cluster, n_boot, rng, alpha):
    """Ratio sum(num)/sum(den) with a cluster bootstrap (clusters = episodes, all their items together). -> (point, lo, hi)."""
    num, den, cluster = np.asarray(num, float), np.asarray(den, float), np.asarray(cluster)
    u = np.unique(cluster)
    sn = np.array([num[cluster == c].sum() for c in u])
    sd = np.array([den[cluster == c].sum() for c in u])
    point = sn.sum() / sd.sum() if sd.sum() != 0 else np.nan
    ix = rng.randint(0, len(u), size=(n_boot, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = sn[ix].sum(1) / sd[ix].sum(1)
    lo, hi = pct(b, alpha)
    return fl(point), lo, hi, int(len(u))


def r2_model(arrs, readout, real_area, lidx, idx_list, crit, n_boot, seed, alpha):
    out = {"C1": {}, "C2": {}, "C3": {}}
    # C1: per-level ratio (frames 1..12 merged) and size slope on real tokens, episode-cluster bootstrap (shared draws)
    read = np.asarray(arrs["area__%s__real" % readout], float)[:, 1:K + 1]
    real = real_area[:, 1:K + 1]
    rl, gl = MT.level_means(read, lidx, L).mean(1), MT.level_means(real, lidx, L).mean(1)
    bl, bg = MT.boot_level_means(read, idx_list).mean(2), MT.boot_level_means(real, idx_list).mean(2)       # (B,L)
    band = crit["c1_band"]
    ratio_b = bl / bg
    sl_b, _ = MT.slopes(bl, bg, 3)
    sl, _ = MT.slopes(rl, gl, 3)
    for i, l in enumerate(LEVELS):
        lo, hi = pct(ratio_b[:, i], alpha)
        out["C1"][l] = dict({"ratio": fl(rl[i] / gl[i]), "ci_lo": lo, "ci_hi": hi, "band": band}, **band_pos(rl[i] / gl[i], lo, hi, band))
    lo, hi = pct(sl_b, alpha)
    out["C1"]["slope"] = dict({"ratio": fl(sl), "ci_lo": lo, "ci_hi": hi, "band": band}, **band_pos(float(sl), lo, hi, band))
    # C2 / C3 from the calibration items
    lv, kk, ep = np.asarray(arrs["cal__level"]).astype(str), np.asarray(arrs["cal__k"]), np.asarray(arrs["cal__ep"])
    A0, A2, A3, dA = (np.asarray(arrs["cal__A0__%s" % readout], float), np.asarray(arrs["cal__A_c2__%s" % readout], float),
                      np.asarray(arrs["cal__A_c3__%s" % readout], float), np.asarray(arrs["cal__dA_true"], float))
    rng2, rng3 = np.random.RandomState(int(seed) + 1), np.random.RandomState(int(seed) + 2)
    for l in sorted(set(lv.tolist())):
        m = lv == l
        p, lo, hi, n = cluster_ratio_ci((A2 - A0)[m], dA[m], ep[m], n_boot, rng2, alpha)
        out["C2"][l] = dict({"ratio": p, "ci_lo": lo, "ci_hi": hi, "n_episodes": n, "n_items": int(m.sum()), "band": crit["c2_band"]}, **band_pos(p, lo, hi, crit["c2_band"]))
        for k in sorted(set(kk[m].tolist())):
            mk = m & (kk == k)
            p, lo, hi, n = cluster_ratio_ci(A3[mk], A0[mk], ep[mk], n_boot, rng3, alpha)
            tol = crit["c3_tol"]
            rel = None if p is None else p - 1.0
            out["C3"]["%s/k%d" % (l, k)] = dict({"rel_change": rel, "ci_lo": None if lo is None else lo - 1.0, "ci_hi": None if hi is None else hi - 1.0, "n_episodes": n, "n_items": int(mk.sum()),
                                                 "band": [-tol, tol]}, **band_pos(rel, None if lo is None else lo - 1.0, None if hi is None else hi - 1.0, [-tol, tol]))
    return out


# ============================================================================================ R3
def r3_model(arrs, readout, real12, lidx, idx_list, alpha):
    """drop = S_1 - S_12. Variants per readout and model: (a) ol_feedback and tf1 drops, gap_k = S_tf1[k] - S_ol[k] (drop relative to the same-k tf1 S_k),
    (b) leave-one-level-out, (c) median aggregation over episodes. All with the same episode draws."""
    preds = {m: pred_of(arrs, readout, m) for m in ("ol_feedback", "tf1")}
    pm = {m: MT.level_means(p, lidx, L) for m, p in preds.items()}
    bpm = {m: MT.boot_level_means(p, idx_list) for m, p in preds.items()}
    rm, brm = MT.level_means(real12, lidx, L), MT.boot_level_means(real12, idx_list)
    mdm = {m: level_median(p, lidx) for m, p in preds.items()}
    bmd = {m: boot_level_median(p, idx_list) for m, p in preds.items()}
    rmd, brmd = level_median(real12, lidx), boot_level_median(real12, idx_list)

    def stats(P, BP, R, BR, keep=None):
        S = {m: slopes_levels(P[m], R, keep) for m in P}
        SB = {m: slopes_levels(BP[m], BR, keep) for m in P}
        q = {}
        q["S_ol"], q["S_tf1"] = S["ol_feedback"], S["tf1"]
        qb = {"S_ol": SB["ol_feedback"], "S_tf1": SB["tf1"]}
        for src, ss in ((q, S), (qb, SB)):
            src["drop_ol"] = ss["ol_feedback"][..., 0] - ss["ol_feedback"][..., K - 1]
            src["drop_tf1"] = ss["tf1"][..., 0] - ss["tf1"][..., K - 1]
            src["gap_k12"] = ss["tf1"][..., K - 1] - ss["ol_feedback"][..., K - 1]        # drop relative to the same-k (k=12) tf1 S_k
            src["drop_ol_minus_drop_tf1"] = src["drop_ol"] - src["drop_tf1"]
            src["gap_by_k"] = ss["tf1"] - ss["ol_feedback"]
        return q, qb

    def pack(q, qb, with_ci=True):
        o = {}
        for key in ("drop_ol", "drop_tf1", "gap_k12", "drop_ol_minus_drop_tf1"):
            lo, hi = pct(qb[key], alpha) if with_ci else (None, None)
            o[key] = {"value": fl(q[key]), "ci_lo": lo, "ci_hi": hi}
        o["gap_by_k"] = [fl(v) for v in q["gap_by_k"]]
        o["S_ol"] = [fl(v) for v in q["S_ol"]]
        o["S_tf1"] = [fl(v) for v in q["S_tf1"]]
        return o

    out = {}
    q, qb = stats(pm, bpm, rm, brm)
    out["mean_all_levels"] = pack(q, qb)
    q, qb = stats(mdm, bmd, rmd, brmd)
    out["median_aggregation"] = pack(q, qb)
    lolo = {}
    for j in range(L):
        keep = [i for i in range(L) if i != j]
        q, qb = stats(pm, bpm, rm, brm, keep)
        o = pack(q, qb)
        o.pop("S_ol"), o.pop("S_tf1"), o.pop("gap_by_k")
        lolo[LEVELS[j]] = o
    out["leave_one_level_out_mean"] = lolo
    for key in ("drop_ol", "drop_tf1", "gap_k12", "drop_ol_minus_drop_tf1"):
        v = np.array([lolo[l][key]["value"] for l in LEVELS], float)
        out.setdefault("leave_one_level_out_range", {})[key] = {"min": fl(np.nanmin(v)), "max": fl(np.nanmax(v)), "excluded_level_at_min": LEVELS[int(np.nanargmin(v))], "excluded_level_at_max": LEVELS[int(np.nanargmax(v))]}
    return out


def _rankdata(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


# ============================================================================================ R4
def spearman(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    ra, rb = _rankdata(a[ok]), _rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return None
    return fl(np.corrcoef(ra, rb)[0, 1])


def r4_model(arrs, readouts, lidx, modes):
    out = {}
    for m in modes:
        P = {r: pred_of(arrs, r, m) for r in readouts}
        for i, a in enumerate(readouts):
            for b in readouts[i + 1:]:
                pooled = spearman(P[a], P[b])
                within = [spearman(P[a][lidx == l], P[b][lidx == l]) for l in range(L)]
                ep_mean = spearman(P[a].mean(1), P[b].mean(1))
                lm_a, lm_b = MT.level_means(P[a], lidx, L), MT.level_means(P[b], lidx, L)
                wv = [w for w in within if w is not None]
                out["%s|%s|%s" % (m, a, b)] = {"pooled_episode_frame": pooled, "within_level_mean": fl(np.mean(wv)) if wv else None, "within_level_by_level": dict(zip(LEVELS, within)),
                                               "episode_frame_mean": ep_mean, "level_mean_k1": spearman(lm_a[:, 0], lm_b[:, 0]), "level_mean_k12": spearman(lm_a[:, K - 1], lm_b[:, K - 1])}
    return out


# ============================================================================================ outputs
def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def flatten_r2(r2):
    c1, c2, c3 = [], [], []
    for (cond, seed, r), v in r2.items():
        base = {"condition": cond, "seed": seed, "readout": RNAMES[r]}
        for l, d in v["C1"].items():
            c1.append(dict(base, item=l, **{k: d[k] for k in ("ratio", "ci_lo", "ci_hi", "point_in_band", "ci_position")}))
        for l, d in v["C2"].items():
            c2.append(dict(base, level=l, n_episodes=d["n_episodes"], **{k: d[k] for k in ("ratio", "ci_lo", "ci_hi", "point_in_band", "ci_position")}))
        for l, d in v["C3"].items():
            c3.append(dict(base, cell=l, n_episodes=d["n_episodes"], **{k: d[k] for k in ("rel_change", "ci_lo", "ci_hi", "point_in_band", "ci_position")}))
    return c1, c2, c3


def make_figures(outdir, cfg, r1_all, r2, r3, advis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = cfg["conditions"]
    ro = cfg["readouts"]
    cols = {"rd": "tab:blue", "rp_all9": "tab:orange", "rp_ind": "tab:green", "rk": "tab:red"}
    lab = "%s (figure title notes: %s)" % ("", LABEL)
    # Fig 1: ind-level A/A_real vs k, tf1 and ol_feedback
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ci, cond in enumerate(conds):
        for mi, mode in enumerate(("tf1", "ol_feedback")):
            a = ax[mi, ci]
            for r in ro:
                for s in range(3):
                    rows = sorted([x for x in r1_all if x["condition"] == cond and x["readout"] == r and x["mode"] == mode and x["level"] == "ind" and x["seed"] == s], key=lambda x: x["k"])
                    a.plot([x["k"] for x in rows], [x["ratio"] for x in rows], color=cols[r], alpha=0.8, ls=["-", "--", ":"][s], label=RNAMES[r] if s == 0 else None)
            a.axhspan(0.9, 1.1, color="gray", alpha=0.2)
            a.set_title("%s, %s, ind level" % (cond, mode), fontsize=9)
            a.set_xlabel("k")
            a.set_ylabel("A / A_real")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("R1 ind-level A/A_real (line style = seed 0/1/2; gray = advisory band 0.9-1.1). " + LABEL, fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "fig1_ind_AoverAreal.png", dpi=110)
    plt.close(fig)
    # Fig 2: seed-mean A/A_real by level at k=12 per mode, with CI
    fig, ax = plt.subplots(len(conds), 3, figsize=(13, 7), sharey=True)
    for ci, cond in enumerate(conds):
        for mi, mode in enumerate(cfg["modes_r1"]):
            a = ax[ci, mi]
            for r in ro:
                rows = [x for x in r1_all if x["condition"] == cond and x["readout"] == r and x["mode"] == mode and x["seed"] == "mean" and x["k"] == 12]
                rows = sorted(rows, key=lambda x: LEVELS.index(x["level"]))
                xs = np.arange(L) + 0.06 * (ro.index(r) - 1.5)
                a.errorbar(xs, [x["ratio"] for x in rows], yerr=[[x["ratio"] - x["ci_lo"] for x in rows], [x["ci_hi"] - x["ratio"] for x in rows]], fmt="o", ms=3, color=cols[r], label=RNAMES[r], capsize=1)
            a.axhline(1.0, color="k", lw=0.5)
            a.set_xticks(range(L))
            a.set_xticklabels(LEVELS, rotation=60, fontsize=7)
            a.set_title("%s, %s, k=12, seed mean" % (cond, mode), fontsize=8)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("R1 A/A_real by level at k=12 (95% episode-cluster bootstrap CI). " + LABEL, fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "fig2_level_AoverAreal_k12.png", dpi=110)
    plt.close(fig)
    # Fig 3: R2 forest (C1 per-level ratio ind & a248, C2 both levels, C3 all cells), all models, one panel per readout
    fig, ax = plt.subplots(1, 3, figsize=(15, 7))
    keys = sorted(r2)
    for p, (item, field) in enumerate((("C1", None), ("C2", None), ("C3", None))):
        a = ax[p]
        ys, yl = [], []
        y = 0
        for key in keys:
            cond, seed, r = key
            for name, d in r2[key][item].items():
                v = d["ratio"] if item != "C3" else d["rel_change"]
                a.errorbar(v, y, xerr=[[v - d["ci_lo"]], [d["ci_hi"] - v]], fmt="o", ms=2, lw=0.6, color=cols[r])
                y += 1
        band = {"C1": [0.9, 1.1], "C2": [0.8, 1.2], "C3": [-0.1, 0.1]}[item]
        a.axvspan(band[0], band[1], color="gray", alpha=0.2)
        a.set_title("%s (95%% CI; gray = existing band)" % item, fontsize=9)
        a.set_yticks([])
    fig.suptitle("R2 C1/C2/C3 ratios with episode-cluster bootstrap CI, all 6 models x 4 readouts (color = readout). " + LABEL, fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "fig3_R2_forest.png", dpi=110)
    plt.close(fig)
    # Fig 4: R3 drops
    fig, ax = plt.subplots(1, len(conds), figsize=(13, 5), sharey=True)
    for ci, cond in enumerate(conds):
        a = ax[ci]
        xs, labs = [], []
        i = 0
        for r in ro:
            for s in range(3):
                d = r3[(cond, s, r)]
                for vi, (nm, v, mk) in enumerate((("drop_ol mean", d["mean_all_levels"]["drop_ol"]["value"], "o"), ("gap_k12 mean", d["mean_all_levels"]["gap_k12"]["value"], "s"),
                                                  ("drop_ol median", d["median_aggregation"]["drop_ol"]["value"], "^"), ("drop_tf1 mean", d["mean_all_levels"]["drop_tf1"]["value"], "x"))):
                    a.plot(i, v, mk, color=cols[r], label=nm if (r == ro[0] and s == 0) else None, ms=5)
                lo_ = d["leave_one_level_out_range"]["drop_ol"]
                a.vlines(i, lo_["min"], lo_["max"], color=cols[r], lw=1, alpha=0.5)
                xs.append(i)
                labs.append("%s s%d" % (RNAMES[r], s))
                i += 1
        a.axhline(0.2, color="gray", ls="--", lw=0.8)
        a.set_xticks(xs)
        a.set_xticklabels(labs, rotation=70, fontsize=6)
        a.set_title(cond, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.suptitle("R3 drops (o drop S1-S12 ol_feedback; vertical line = leave-one-level-out range; s gap = tf1 S_12 - ol S_12; dashed 0.2 = existing threshold, not applied here). " + LABEL, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig4_R3_drops.png", dpi=110)
    plt.close(fig)


# ============================================================================================ main
def main_run(do_reproduce_only=False):
    cfg, ecfg = load_cfg(), exp_cfg()
    crit = ecfg["criteria"]
    root = Path(cfg["paths"]["cache_root"]).expanduser()
    with open((HERE / cfg["paths"]["results_json"]).resolve(), encoding="utf-8") as f:
        ref = json.load(f)
    real_area = load_real_area(root, cfg["paths"]["cov"])
    lidx = lidx_default()
    real12 = real_area[:, 1:K + 1]
    idx_list = make_boot(lidx, cfg["n_boot"], cfg["seed"])
    br, rm = MT.boot_level_means(real12, idx_list), MT.level_means(real12, lidx, L)
    alpha = cfg["alpha"]
    repro = {"per_model": {}, "tol": cfg["reproduction_tol"]}
    r1_all, r2, r3, r4 = [], {}, {}, {}
    ro = cfg["readouts"]
    r1_cache = {}
    models = {}
    stop = False
    for cond in cfg["conditions"]:
        for seed in cfg["train_seeds"]:
            f = root / cfg["paths"]["extract_dir"] / ("exp002_%s_s%d.npz" % (cond, seed))
            arrs = load_model(f)
            assert np.array_equal(arrs["eval_idx"], np.arange(900, 1800))
            mx, parts, n = reproduce_one(arrs, ref["models"][cond][str(seed)], real_area, lidx, ro, cfg["modes_reproduce"])
            repro["per_model"]["%s/s%d" % (cond, seed)] = {"max_abs_diff": mx, "by_quantity": parts, "n_compared": n}
            print("reproduce %s s%d: max abs diff %.3e" % (cond, seed, mx), flush=True)
            if not (mx <= cfg["reproduction_tol"]):
                stop = True
            if not do_reproduce_only and not stop:
                # keep only what R1..R4 need
                for r in ro:
                    for m in cfg["modes_r1"]:
                        r1_cache[(cond, seed, r, m)] = pred_of(arrs, r, m)
                for r in ro:
                    r2[(cond, seed, r)] = r2_model(arrs, r, real_area, lidx, idx_list, crit, cfg["n_boot"], cfg["seed"], alpha)
                    r3[(cond, seed, r)] = r3_model(arrs, r, real12, lidx, idx_list, alpha)
                r4["%s/s%d" % (cond, seed)] = r4_model(arrs, ro, lidx, cfg["modes_r1"])
            del arrs
    repro["max_abs_diff_overall"] = max(v["max_abs_diff"] for v in repro["per_model"].values())
    repro["passed"] = bool(repro["max_abs_diff_overall"] <= cfg["reproduction_tol"])
    if stop or do_reproduce_only:
        with open(HERE / "reproduction_r020.json", "w", encoding="utf-8") as f:
            json.dump({"label": LABEL, "reproduction": repro}, f, indent=1)
        return 0 if repro["passed"] else 3
    # R1
    for cond in cfg["conditions"]:
        for r in ro:
            for m in cfg["modes_r1"]:
                preds = {s: r1_cache[(cond, s, r, m)] for s in cfg["train_seeds"]}
                for row in r1_rows(preds, real12, lidx, idx_list, br, rm, alpha):
                    r1_all.append(dict(row, condition=cond, readout=r, mode=m))
    advis = advisory_rule(r1_all, cfg["advisory_rule"])
    write_csv(HERE / "r1_A_over_Areal.csv", [dict(x, readout_name=RNAMES[x["readout"]]) for x in r1_all], ["condition", "readout_name", "mode", "level", "k", "seed", "ratio", "ci_lo", "ci_hi"])
    c1, c2, c3 = flatten_r2(r2)
    write_csv(HERE / "r2_c1.csv", c1, ["condition", "seed", "readout", "item", "ratio", "ci_lo", "ci_hi", "point_in_band", "ci_position"])
    write_csv(HERE / "r2_c2.csv", c2, ["condition", "seed", "readout", "level", "n_episodes", "ratio", "ci_lo", "ci_hi", "point_in_band", "ci_position"])
    write_csv(HERE / "r2_c3.csv", c3, ["condition", "seed", "readout", "cell", "n_episodes", "rel_change", "ci_lo", "ci_hi", "point_in_band", "ci_position"])
    r3rows = []
    for (cond, seed, r), d in sorted(r3.items()):
        for agg in ("mean_all_levels", "median_aggregation"):
            for key in ("drop_ol", "drop_tf1", "gap_k12", "drop_ol_minus_drop_tf1"):
                v = d[agg][key]
                r3rows.append({"condition": cond, "seed": seed, "readout": RNAMES[r], "variant": agg, "quantity": key, "excluded_level": "", "value": v["value"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]})
        for l, o in d["leave_one_level_out_mean"].items():
            for key, v in o.items():
                r3rows.append({"condition": cond, "seed": seed, "readout": RNAMES[r], "variant": "leave_one_level_out_mean", "quantity": key, "excluded_level": l, "value": v["value"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]})
    write_csv(HERE / "r3_drops.csv", r3rows, ["condition", "seed", "readout", "variant", "quantity", "excluded_level", "value", "ci_lo", "ci_hi"])
    r4rows = []
    for mk, d in sorted(r4.items()):
        for pair, v in d.items():
            m, a, b = pair.split("|")
            r4rows.append({"model": mk, "mode": m, "readout_a": RNAMES[a], "readout_b": RNAMES[b], "pooled_episode_frame": v["pooled_episode_frame"], "within_level_mean": v["within_level_mean"],
                           "episode_frame_mean": v["episode_frame_mean"], "level_mean_k1": v["level_mean_k1"], "level_mean_k12": v["level_mean_k12"]})
    write_csv(HERE / "r4_rank_corr.csv", r4rows, ["model", "mode", "readout_a", "readout_b", "pooled_episode_frame", "within_level_mean", "episode_frame_mean", "level_mean_k1", "level_mean_k12"])
    make_figures(HERE, cfg, r1_all, r2, r3, advis)
    # compact R1 summary into json (full table in the CSV)
    r1_sum = {}
    for cond in cfg["conditions"]:
        for r in ro:
            for m in cfg["modes_r1"]:
                rows = [x for x in r1_all if x["condition"] == cond and x["readout"] == r and x["mode"] == m and x["seed"] == "mean"]
                v = [x["ratio"] for x in rows if x["ratio"] is not None]
                ind = sorted([x for x in rows if x["level"] == "ind"], key=lambda x: x["k"])
                r1_sum["%s/%s/%s" % (cond, RNAMES[r], m)] = {"seed_mean_ratio_min_over_levels_k": fl(min(v)), "seed_mean_ratio_max_over_levels_k": fl(max(v)),
                                                              "ind_level_seed_mean_by_k": [x["ratio"] for x in ind], "ind_level_ci_lo_by_k": [x["ci_lo"] for x in ind], "ind_level_ci_hi_by_k": [x["ci_hi"] for x in ind]}
    key_s = lambda t: "%s/s%d/%s" % (t[0], t[1], RNAMES[t[2]])
    res = {"label": LABEL, "interpretation": None, "verdict": None, "limit": cfg["limit_statement"], "plan": "notes/hypotheses.md, record starting '탐색 재분석 계획 R020 (2026-11-24'",
           "seeds": {"bootstrap": cfg["seed"], "c2_bootstrap": cfg["seed"] + 1, "c3_bootstrap": cfg["seed"] + 2}, "n_boot": cfg["n_boot"], "alpha": alpha,
           "bootstrap_unit": "episode cluster within level (all 12 frames together), shared draws across statistics; C2/C3: calibration episodes (cal__ep) as clusters",
           "real_area_source": "256 * sum(cov.npy[900:1800]) (cov vs mask_feat max abs diff 0.0 px per prep_meta.json); the 002 cache (mask_feat.npy, episodes.json) is not available locally; level order = config order (reproduction of C1 ratios per level confirms it)",
           "reproduction": repro, "advisory_rule": advis, "R1_summary": r1_sum, "R1_full_table": "r1_A_over_Areal.csv",
           "R2": {key_s(k): v for k, v in sorted(r2.items())}, "R3": {key_s(k): v for k, v in sorted(r3.items())}, "R4": r4,
           "definitions": {"A_over_Areal": "level mean predicted (or real-token) area / level mean real mask area, same frame k (1..12); seed 'mean' = mean of the three seed ratios",
                           "R3_drop_ol": "S_1 - S_12 of ol_feedback", "R3_gap_k12": "S_12(tf1) - S_12(ol_feedback) = drop relative to the same-k tf1 S_k", "R3_gap_by_k": "S_k(tf1) - S_k(ol_feedback)",
                           "R3_drop_ol_minus_drop_tf1": "(S_1 - S_12)(ol_feedback) - (S_1 - S_12)(tf1)",
                           "R3_leave_one_level_out": "S_k refit on 8 levels, each level excluded once", "R3_median_aggregation": "level medians over episodes (pred and real) instead of level means",
                           "R4": "Spearman between readouts over (episode, frame) items pooled; mean of per-level Spearman; over frame-mean per episode; over the 9 level means at k=1 and k=12",
                           "band_position": "descriptive only: point_in_band, ci_inside_band / ci_overlaps_band_edge / ci_outside_band against the existing bands"}}
    with open(HERE / "results_r020.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("advisory rule: n_cells %d, n_violating %d" % (advis["n_cells"], advis["n_violating"]))
    return 0


# ============================================================================================ selftest
def selftest():
    n_ok = n_all = 0

    def chk(name, cond):
        nonlocal n_ok, n_all
        n_all += 1
        n_ok += int(bool(cond))
        print(("PASS " if cond else "FAIL ") + name)

    rng = np.random.RandomState(0)
    lidx = lidx_default()
    nominal = np.array([0.259, 0.399, 0.599, 0.801, 1.0, 1.249, 1.6, 2.0, 2.479])
    real_area = np.zeros((900, 13))
    real_area[:] = (2400.0 * nominal[lidx])[:, None] * rng.uniform(0.9, 1.1, size=(900, 13))
    real12 = real_area[:, 1:13]
    idx = make_boot(lidx, 300, 1)
    br, rm = MT.boot_level_means(real12, idx), MT.level_means(real12, lidx, L)
    # 1. R1: constant factor
    preds = {s: real12 * 1.2 for s in (0, 1, 2)}
    rows = r1_rows(preds, real12, lidx, idx, br, rm, 0.05)
    chk("R1 ratio = 1.2 for all rows", all(abs(r["ratio"] - 1.2) < 1e-9 for r in rows))
    chk("R1 CI of a constant ratio has zero width", all(abs(r["ci_lo"] - 1.2) < 1e-9 and abs(r["ci_hi"] - 1.2) < 1e-9 for r in rows))
    chk("R1 row count = (3 seeds + mean) x 9 levels x 12 k", len(rows) == 4 * 9 * 12)
    # per-level factor known, seed mean known
    f = np.linspace(0.8, 1.2, 9)
    preds = {0: real12 * f[lidx][:, None], 1: real12 * (f[lidx] + 0.1)[:, None]}
    rows = r1_rows(preds, real12, lidx, idx, br, rm, 0.05)
    mrow = [r for r in rows if r["seed"] == "mean" and r["level"] == "a248" and r["k"] == 5][0]
    chk("R1 seed mean per level known (1.25)", abs(mrow["ratio"] - (f[8] + 0.05)) < 1e-9)
    # noisy pred: CI contains the point and has width > 0
    p = real12 * rng.uniform(0.7, 1.3, size=real12.shape)
    rows = r1_rows({0: p}, real12, lidx, idx, br, rm, 0.05)
    chk("R1 noisy: CI brackets point, width > 0", all(r["ci_lo"] <= r["ratio"] <= r["ci_hi"] and r["ci_hi"] > r["ci_lo"] for r in rows))
    # 2. advisory rule
    cells = []
    for cond in ("single_ind", "multi_60_ind_160"):
        for r in ("rd", "rk", "rp_all9"):
            for s in (0, 1, 2):
                for k in range(1, 13):
                    cells.append({"condition": cond, "readout": r, "mode": "tf1", "seed": s, "level": "ind", "k": k, "ratio": 1.0})
                    cells.append({"condition": cond, "readout": r, "mode": "tf1", "seed": s, "level": "a248", "k": k, "ratio": 3.0})
                    cells.append({"condition": cond, "readout": r, "mode": "ol_feedback", "seed": s, "level": "ind", "k": k, "ratio": 3.0})
    rule = load_cfg()["advisory_rule"]
    a = advisory_rule(cells, rule)
    chk("advisory: only ind/tf1/RD,RK counted (2 cond x 3 seeds x 2 readouts x 12 = 144 cells)", a["n_cells"] == 144)
    chk("advisory: no violation -> all_in_band", a["all_in_band"] and a["n_violating"] == 0)
    cells[0]["ratio"] = 1.1000001           # single_ind rd s0 k1 ind tf1
    bad = [c for c in cells if c["condition"] == "multi_60_ind_160" and c["readout"] == "rk" and c["seed"] == 2 and c["k"] == 7 and c["level"] == "ind" and c["mode"] == "tf1"][0]
    bad["ratio"] = 0.8999
    a = advisory_rule(cells, rule)
    chk("advisory: two violating cells reported exactly", a["n_violating"] == 2 and {(v["condition"], v["readout"], v["seed"], v["k"]) for v in a["violating_cells"]} == {("single_ind", "rd", 0, 1), ("multi_60_ind_160", "rk", 2, 7)})
    chk("advisory: per-(condition,seed) flags", (not a["per_condition_seed"]["single_ind/s0"]["all_in_band"]) and a["per_condition_seed"]["single_ind/s1"]["all_in_band"] and not a["all_in_band"])
    cells2 = [dict(c, ratio=(None if (c["k"] == 3 and c["readout"] == "rd" and c["seed"] == 1) else c["ratio"])) for c in cells]
    chk("advisory: None ratio counts as violating", advisory_rule(cells2, rule)["n_violating"] >= 3)
    # 3. R3 exact slopes: pred = real^s_k
    sol = 1.0 - 0.05 * np.arange(K)
    stf = np.full(K, 0.9)
    ar = {"area__rd__ol_feedback": real12 ** sol[None, :] * 1.0, "area__rd__tf1": real12 ** stf[None, :]}
    # make real constant within a level so the slope is exact
    lm = MT.level_means(real12, lidx, L)
    real_c = lm[lidx]
    ar = {"area__rd__ol_feedback": real_c ** sol[None, :], "area__rd__tf1": real_c ** stf[None, :]}
    out = r3_model(ar, "rd", real_c, lidx, idx, 0.05)
    m = out["mean_all_levels"]
    chk("R3 S_ol known", np.allclose(m["S_ol"], sol, atol=1e-9) and np.allclose(m["S_tf1"], stf, atol=1e-9))
    chk("R3 drop_ol = 0.55, drop_tf1 = 0, gap_k12 = 0.9-0.45 = 0.45 (S_ol[12] = 0.45)", abs(m["drop_ol"]["value"] - 0.55) < 1e-9 and abs(m["drop_tf1"]["value"]) < 1e-9 and abs(m["gap_k12"]["value"] - 0.45) < 1e-9)
    chk("R3 drop_ol_minus_drop_tf1 = 0.55", abs(m["drop_ol_minus_drop_tf1"]["value"] - 0.55) < 1e-9)
    chk("R3 gap_by_k = 0.9 - sol", np.allclose(m["gap_by_k"], stf - sol, atol=1e-9))
    chk("R3 leave-one-level-out equals the same values for every excluded level (exact power law)", all(abs(o["drop_ol"]["value"] - 0.55) < 1e-9 for o in out["leave_one_level_out_mean"].values()))
    chk("R3 median aggregation equals mean here", abs(out["median_aggregation"]["drop_ol"]["value"] - 0.55) < 1e-9)
    chk("R3 CI of exact data has zero width", abs(m["drop_ol"]["ci_hi"] - m["drop_ol"]["ci_lo"]) < 1e-9)
    # leave-one-level-out detects an outlier level: make level 'a248' deviate in ol
    ol2 = (real_c ** sol[None, :]).copy()
    ol2[lidx == 8] *= 0.5
    ar2 = {"area__rd__ol_feedback": ol2, "area__rd__tf1": real_c ** stf[None, :]}
    out2 = r3_model(ar2, "rd", real_c, lidx, idx, 0.05)
    rngv = out2["leave_one_level_out_range"]["drop_ol"]
    chk("R3 LOLO excluding the outlier level restores 0.55 and differs from the all-level value", abs(out2["leave_one_level_out_mean"]["a248"]["drop_ol"]["value"] - 0.55) < 1e-9 and abs(out2["mean_all_levels"]["drop_ol"]["value"] - 0.55) > 1e-3)
    chk("R3 LOLO range reports the excluded level", rngv["excluded_level_at_min"] == "a248" or rngv["excluded_level_at_max"] == "a248")
    # median vs mean: a level whose episodes are [1,1,...,huge]
    area = np.ones((900, 12))
    area[0, :] = 1000.0                       # one outlier episode in level 0 (100 episodes)
    chk("level_median ignores a single outlier, level_means does not", abs(level_median(area, lidx)[0, 0] - 1.0) < 1e-12 and MT.level_means(area, lidx, L)[0, 0] > 10)
    bm = boot_level_median(area, idx)
    chk("boot_level_median shape and range", bm.shape == (300, 9, 12) and np.nanmax(bm[:, 0]) <= 1000.0)
    # 4. R4
    P1 = rng.uniform(1, 10, size=(900, 12))
    arr = {"area__a__tf1": P1, "area__b__tf1": np.exp(P1), "area__c__tf1": -P1}
    o = r4_model(arr, ["a", "b", "c"], lidx, ["tf1"])
    chk("R4 monotone transform -> rho 1", abs(o["tf1|a|b"]["pooled_episode_frame"] - 1) < 1e-12 and abs(o["tf1|a|b"]["within_level_mean"] - 1) < 1e-12)
    lin = r4_model({"area__a__tf1": P1 + lidx[:, None], "area__b__tf1": 3 * (P1 + lidx[:, None]) + 5}, ["a", "b"], lidx, ["tf1"])["tf1|a|b"]
    chk("R4 linear transform -> level-mean rho 1 at k1 and k12", abs(lin["level_mean_k1"] - 1) < 1e-12 and abs(lin["level_mean_k12"] - 1) < 1e-12)
    chk("R4 reversed order -> rho -1", abs(o["tf1|a|c"]["pooled_episode_frame"] + 1) < 1e-12 and abs(o["tf1|a|c"]["episode_frame_mean"] + 1) < 1e-12)
    chk("R4 independent noise -> |rho| small", abs(spearman(rng.randn(5000), rng.randn(5000))) < 0.06)
    chk("R4 ties handled (average ranks): constant -> None", spearman(np.ones(10), np.arange(10)) is None)
    # 5. R2 pieces
    ep = np.repeat(np.arange(24), 4)
    num = 2.0 * np.ones(96)
    den = 1.0 * np.ones(96)
    p, lo, hi, n = cluster_ratio_ci(num, den, ep, 500, np.random.RandomState(0), 0.05)
    chk("cluster_ratio_ci constant ratio 2, zero-width CI, 24 clusters", abs(p - 2) < 1e-12 and abs(lo - 2) < 1e-12 and abs(hi - 2) < 1e-12 and n == 24)
    num2 = np.repeat(rng.uniform(1, 3, 24), 4)
    p, lo, hi, n = cluster_ratio_ci(num2, den, ep, 500, np.random.RandomState(0), 0.05)
    chk("cluster_ratio_ci: items of one episode are resampled together (CI > 0 width, brackets point)", lo < p < hi)
    bp = band_pos(1.0, 0.95, 1.05, [0.9, 1.1])
    chk("band_pos inside", bp["ci_position"] == "ci_inside_band" and bp["point_in_band"])
    chk("band_pos straddle", band_pos(1.08, 1.0, 1.2, [0.9, 1.1])["ci_position"] == "ci_overlaps_band_edge")
    chk("band_pos outside", band_pos(1.5, 1.4, 1.6, [0.9, 1.1])["ci_position"] == "ci_outside_band" and not band_pos(1.5, 1.4, 1.6, [0.9, 1.1])["point_in_band"])
    # 6. R2 on a synthetic model with known C1/C2/C3
    n_cal = 24
    cal_ep, cal_lv, cal_k, cal_dA = [], [], [], []
    for lvn, base in (("a248", 1700), ("a026", 900)):
        for e in range(n_cal):
            for k in (1, 4, 8, 12):
                cal_ep.append(base + e)
                cal_lv.append(lvn)
                cal_k.append(k)
                cal_dA.append(100.0)
    cal_dA = np.array(cal_dA)
    A0 = np.full(len(cal_dA), 1000.0)
    ar = {"area__rd__real": real_area * 1.0, "cal__ep": np.array(cal_ep), "cal__level": np.array(cal_lv), "cal__k": np.array(cal_k), "cal__dA_true": cal_dA,
          "cal__A0__rd": A0, "cal__A_c2__rd": A0 + 0.9 * cal_dA, "cal__A_c3__rd": A0 * 1.05}
    crit = exp_cfg()["criteria"]
    out = r2_model(ar, "rd", real_area, lidx, idx, crit, 200, 7, 0.05)
    chk("R2 C1 ratios = 1 exactly, slope = 1", all(abs(out["C1"][l]["ratio"] - 1) < 1e-12 for l in LEVELS) and abs(out["C1"]["slope"]["ratio"] - 1) < 1e-9)
    chk("R2 C1 CI brackets and lies inside the band for 1.0 reads", all(out["C1"][l]["ci_lo"] <= 1 <= out["C1"][l]["ci_hi"] for l in LEVELS) and out["C1"]["a248"]["ci_position"] == "ci_inside_band")
    chk("R2 C2 ratio 0.9 both levels, zero-width CI", all(abs(out["C2"][l]["ratio"] - 0.9) < 1e-12 and abs(out["C2"][l]["ci_hi"] - out["C2"][l]["ci_lo"]) < 1e-12 for l in ("a248", "a026")))
    chk("R2 C3 rel_change 0.05 for all 8 cells, inside band", len(out["C3"]) == 8 and all(abs(v["rel_change"] - 0.05) < 1e-12 and v["ci_position"] == "ci_inside_band" for v in out["C3"].values()))
    chk("R2 recomputed C2/C3 helpers agree", abs(c2_recompute(ar, "rd")["a248"] - 0.9) < 1e-12 and abs(c3_recompute(ar, "rd")["a026/k4"] - 0.05) < 1e-12)
    # 7. loader and reproduction on a synthetic npz + synthetic results entry
    with tempfile.TemporaryDirectory() as td:
        arrs = {"eval_idx": np.arange(900, 1800), "junk__x": np.zeros(3)}
        for r in ("rd", "rp_all9", "rp_ind", "rk"):
            arrs["area__%s__real" % r] = real_area * rng.uniform(0.95, 1.05)
            for m in ("ol_feedback", "ol_reset", "tf1", "noise"):
                arrs["area__%s__%s" % (r, m)] = real12 * rng.uniform(0.6, 1.4, size=real12.shape)
            for key in ("A0", "A_c2", "A_c3"):
                arrs["cal__%s__%s" % (key, r)] = np.array(ar["cal__A0__rd"]) * (1.0 + 0.01 * rng.randn(len(cal_dA)))
        for key in ("ep", "level", "k", "dA_true"):
            arrs["cal__" + key] = ar["cal__" + key]
        np.savez(Path(td) / "m.npz", **arrs)
        ld = load_model(Path(td) / "m.npz")
        chk("load_model keeps area__/cal__/eval_idx only", "junk__x" not in ld and "eval_idx" in ld and "area__rd__tf1" in ld)
        res_m = {"readouts": {}, "calibration": {}}
        for r in ("rd", "rp_all9", "rp_ind", "rk"):
            res_m["readouts"][r] = {}
            for m in ("ol_feedback", "ol_reset", "tf1", "noise", "persistence", "real_tokens"):
                S = MT.size_curve(pred_of(ld, r, m), real12, lidx, L, None, 3)["point"]
                res_m["readouts"][r][m] = {"S": [None if not np.isfinite(v) else float(v) for v in S]}
            ratios, slope = c1_recompute(ld, r, real_area, lidx)
            c2 = c2_recompute(ld, r)
            c3 = c3_recompute(ld, r)
            res_m["calibration"][r] = {"c1": {"ratios": ratios.tolist(), "slope": slope}, "c2": {k: {"ratio": v} for k, v in c2.items()}, "c3": {k: {"rel_change": v} for k, v in c3.items()}}
        mx, parts, nn = reproduce_one(ld, res_m, real_area, lidx, ["rd", "rp_all9", "rp_ind", "rk"], ["ol_feedback", "ol_reset", "tf1", "noise", "persistence", "real_tokens"])
        chk("reproduce_one: 0 difference on self-consistent synthetic results; all five quantity groups compared", mx == 0.0 and all(v > 0 for v in nn.values()))
        res_m["readouts"]["rd"]["tf1"]["S"][4] += 1e-3
        mx2, _, _ = reproduce_one(ld, res_m, real_area, lidx, ["rd"], ["tf1"])
        chk("reproduce_one detects a 1e-3 perturbation of S", abs(mx2 - 1e-3) < 1e-9)
        res_m["calibration"]["rd"]["c3"]["a026/k8"]["rel_change"] += 2e-3
        mx3, parts3, _ = reproduce_one(ld, res_m, real_area, lidx, ["rd"], [])
        chk("reproduce_one detects a 2e-3 perturbation of C3", abs(parts3["C3_rel_change"] - 2e-3) < 1e-9)
    # 8. real area from cov: 256 * sum
    with tempfile.TemporaryDirectory() as td:
        cov = np.zeros((1800, 13, 196), np.float16)
        cov[900:, :, :10] = 0.5
        np.save(Path(td) / "cov.npy", cov)
        ra = load_real_area(td, "cov.npy")
        chk("real area = 256 * sum(cov) of rows 900..1799", ra.shape == (900, 13) and np.allclose(ra, 256 * 5.0))
    chk("default lidx: 100 per level, config order", np.array_equal(np.bincount(lidx), np.full(9, 100)))
    print("selftest: %d/%d passed" % (n_ok, n_all))
    return 0 if n_ok == n_all else 1


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "selftest":
        sys.exit(selftest())
    elif cmd == "reproduce":
        sys.exit(main_run(do_reproduce_only=True))
    elif cmd == "run":
        sys.exit(main_run())
    print(__doc__)
    sys.exit(2)
