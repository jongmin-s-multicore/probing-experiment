"""CPU analysis of 022 (numpy only; imports 002 probes/directions/evalgrid/stats and 006 lib/stages_an.retrain_fit_apply unmodified). Numbers only: no thresholds, no verdict, no interpretation.
Cell = (condition, train seed, mode, step k, node). Probe kinds:
  retrained   linear_pooled ridge refitted per cell on the probe-training rows' feature of the same cell (006 retrain_fit_apply), label of frame k, 5 probe seeds
  fixed_ruler ridge fitted per node on the TEACHER-FORCED hidden of ALL 12 steps of the probe-training rows, applied unchanged to every mode/step of the test rows
  transfer    the 006 / 002 probe fitted once on real encoder tokens (frames 0..11 of the probe-training rows), applied to the out node only"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, MODES, NODES

SCALARS = ["r2_unseen", "r2_trained", "r2_all", "mae_unseen", "mae_trained", "mae_all", "r2c_unseen", "r2c_trained", "r2c_all"]
ROLES = ["unseen", "trained", "all"]
OUT = NODES.index("out")


class Ctx:
    """Rows, labels, masks of the cache (or mini cache). Same definitions as 006 Ctx (probe-training rows first, then test rows)."""

    def __init__(self, cfg, cfg2, rows):
        from exp002 import evalgrid as EG
        self.cfg, self.cfg2, self.rows, self.EG = cfg, cfg2, rows, EG
        tr, te = EG.split_rows(rows)
        self.Etr, self.Ete, self.E = len(tr), len(te), len(rows)
        assert all(r["part"] == "train" for r in rows[:self.Etr]) and all(r["part"] == "test" for r in rows[self.Etr:]), "rows must be train first, then test"
        self.levels = list(cfg["levels"])
        self.lvl_idx = EG.level_index(te, self.levels)
        self.nominal = np.array([r["nominal_log_area"] for r in te])
        self.rmasks = EG.role_masks(te)
        self.Yp = EG.make_labels(cfg2, rows, None, "log_nominal_area_ratio")           # (E,13) episode constant
        self.var_all = float(np.var(self.nominal))                                       # common label variance over ALL test episodes (008 definition)
        self.steps = list(range(1, int(cfg["horizon"]) + 1))
        self.frames_tr = EG.windows(cfg2)["all"]
        self.seeds = [int(s) for s in cfg["probe"]["seeds"]]


# ------------------------------------------------------------------------------------------------ one cell -> numbers
def cell_numbers(ctx, H, want_levels=True):
    """H (P, Ete) predictions of P probe seeds for the test rows (label = nominal log area ratio). Returns dict of scalars (mean over probe seeds), per-probe-seed R2, level means."""
    from exp002 import stats as ST
    from . import base as _b  # noqa: F401
    import exp006.lib as L
    y = ctx.nominal
    S = L.cells_from_pred(y, H)                                                          # (P, n, 7)
    out = {}
    for role in ROLES:
        m = ctx.rmasks[role]
        tot = S[:, m].sum(1)                                                             # (P, 7)
        r2p = np.asarray(ST.metric_from_sums(tot, "r2"), float)
        n, sy, sh, syy, shh, syh, sabs = [tot[:, i] for i in range(7)]
        mse = (syy - 2 * syh + shh) / n
        out["r2_" + role] = float(np.nanmean(r2p)) if np.isfinite(r2p).any() else float("nan")
        out["r2_seeds_" + role] = r2p
        out["mae_" + role] = float(np.mean(sabs / n))
        out["r2c_" + role] = float(np.mean(1.0 - mse / ctx.var_all))
    if want_levels:
        Hm = np.asarray(H, float).mean(0)
        out["level_mean_pred"] = np.array([Hm[ctx.lvl_idx == l].mean() if (ctx.lvl_idx == l).any() else np.nan for l in range(len(ctx.levels))])
    return out


class Cube:
    """Accumulates cell numbers into arrays shaped (modes, steps, nodes) per metric."""

    def __init__(self, n_nodes, n_seeds, n_levels):
        sh = (len(MODES), 12, n_nodes)
        self.a = {m: np.full(sh, np.nan) for m in SCALARS}
        self.seeds = {r: np.full((n_seeds,) + sh, np.nan) for r in ROLES}
        self.lm = np.full(sh + (n_levels,), np.nan)
        self.alpha = np.full((n_seeds,) + sh, np.nan)

    def put(self, mi, k, ni, num, alphas=None):
        for m in SCALARS:
            self.a[m][mi, k, ni] = num[m]
        for r in ROLES:
            self.seeds[r][:, mi, k, ni] = num["r2_seeds_" + r]
        self.lm[mi, k, ni] = num["level_mean_pred"]
        if alphas is not None:
            self.alpha[:, mi, k, ni] = alphas

    def to_dict(self, with_alpha):
        d = {m: self.a[m] for m in SCALARS}
        for r in ROLES:
            d["r2_probe_seeds_" + r] = self.seeds[r]
        d["level_mean_pred"] = self.lm
        if with_alpha:
            d["alpha_probe_seeds"] = self.alpha
        return d


# ------------------------------------------------------------------------------------------------ probes
def retrained_cube(ctx, pooled):
    """pooled (E,3,12,8,d). 006 retrain_fit_apply on every cell."""
    from exp006.stages_an import retrain_fit_apply
    cube = Cube(len(NODES), len(ctx.seeds), len(ctx.levels))
    for mi in range(len(MODES)):
        for k in range(12):
            ytr = ctx.Yp[:ctx.Etr, k + 1]
            for ni in range(len(NODES)):
                H, al = retrain_fit_apply(ctx, pooled[:ctx.Etr, mi, k, ni], ytr, pooled[ctx.Etr:, mi, k, ni], ctx.seeds)
                cube.put(mi, k, ni, cell_numbers(ctx, H), al)
        log("retrained: mode %s done" % MODES[mi])
    return cube


def fixed_ruler_cube(ctx, pooled):
    """Per node: ridge fitted on the teacher-forced hidden of all 12 steps of the probe-training rows (one sample per row and step, label of that frame, groups = rows),
    applied to the test rows of every mode and step."""
    from exp002 import probes as PR
    cube = Cube(len(NODES), len(ctx.seeds), len(ctx.levels))
    tf = MODES.index("teacher_forced")
    Etr = ctx.Etr
    ytr = ctx.Yp[:Etr, 1:13].reshape(-1)
    ep = np.repeat(np.arange(Etr), 12)
    for ni in range(len(NODES)):
        Xtr = np.asarray(pooled[:Etr, tf, :, ni], np.float32).reshape(Etr * 12, -1)
        Xte = [np.asarray(pooled[Etr:, mi, k, ni], np.float32) for mi in range(len(MODES)) for k in range(12)]
        Hs = {(mi, k): [] for mi in range(len(MODES)) for k in range(12)}
        als = []
        for s in ctx.seeds:
            preds, m = PR.linear_fit_predict(Xtr, ytr, ep, Xte, s, ctx.cfg2)
            als.append(m["alpha"])
            for j, (mi, k) in enumerate(Hs):
                Hs[(mi, k)].append(preds[j])
        for (mi, k), h in Hs.items():
            cube.put(mi, k, ni, cell_numbers(ctx, np.stack(h)), als)
        log("fixed_ruler: node %s done" % NODES[ni])
    return cube


def fit_transfer(ctx, pooled_tokens):
    """The 002 / 006 transfer probe: ridge fitted on real encoder tokens (patch means) of the probe-training rows, frames 0..11, once per probe seed. Returns the list of fitted models."""
    from exp002 import probes as PR
    Etr = ctx.Etr
    fr = ctx.frames_tr
    Xtr = np.asarray(pooled_tokens[:Etr][:, fr], np.float32).reshape(Etr * len(fr), -1)
    ytr = ctx.Yp[:Etr][:, fr].reshape(-1)
    ep = np.repeat(np.arange(Etr), len(fr))
    models = []
    for s in ctx.seeds:
        _, m = PR.linear_fit_predict(Xtr, ytr, ep, [], s, ctx.cfg2)
        models.append(m)
    return models


def transfer_cube(ctx, pooled, models):
    """Transfer probe applied to the out node of every mode and step (test rows). Cube with a single node (out)."""
    from exp002 import directions as D
    cube = Cube(1, len(ctx.seeds), len(ctx.levels))
    for mi in range(len(MODES)):
        for k in range(12):
            X = np.asarray(pooled[ctx.Etr:, mi, k, OUT], np.float32)
            H = np.stack([D.ridge_predict(m, X) for m in models])
            cube.put(mi, k, 0, cell_numbers(ctx, H))
    return cube


# ------------------------------------------------------------------------------------------------ differences and seed summaries
DIFFS = {"open_loop_minus_teacher_forced": ("open_loop", "teacher_forced"), "proprio_reset_minus_teacher_forced": ("open_loop_proprio_reset", "teacher_forced"),
         "open_loop_minus_proprio_reset": ("open_loop", "open_loop_proprio_reset")}


def derived(cube_dict):
    """mode differences (steps, nodes) and node-to-node differences (modes, steps, nodes-1) of the scalar metrics of one run."""
    md, nd = {}, {}
    for name, (a, b) in DIFFS.items():
        ia, ib = MODES.index(a), MODES.index(b)
        md[name] = {m: cube_dict[m][ia] - cube_dict[m][ib] for m in SCALARS}
    nd = {m: np.diff(cube_dict[m], axis=-1) for m in SCALARS}
    return md, nd


def seed_stats(stack):
    """stack (n_train_seeds, ...) -> mean and sample SD (ddof 1)."""
    s = np.asarray(stack, float)
    return {"mean": s.mean(0), "sd": (s.std(0, ddof=1) if s.shape[0] > 1 else np.full(s.shape[1:], np.nan)), "n": int(s.shape[0])}


# ------------------------------------------------------------------------------------------------ checks that need the extraction
def check3_from_pooled(pooled, tol):
    d = max(float(np.abs(pooled[:, m, 0] - pooled[:, MODES.index("teacher_forced"), 0]).max()) for m in range(len(MODES)))
    return {"max_abs_diff_step1_all_modes_all_nodes": d, "tol": tol, "pass": bool(d <= tol)}


def check4_vs_006(cfg, results006, run_cubes, tol):
    """|R2 (022 out node, unseen) - R2 (006 F)| for transfer and retrained, modes open_loop and teacher_forced, steps 1..12, 6 runs."""
    F = results006["F"]["runs"]
    rows, worst, any_nonfinite = [], 0.0, False
    for run, c in run_cubes.items():
        for probe in ("transfer", "retrained"):
            for mode in ("open_loop", "teacher_forced"):
                mi = MODES.index(mode)
                if probe == "transfer":
                    mine = np.asarray(c["transfer"]["r2_unseen"], float)[mi, :, 0]
                else:
                    mine = np.asarray(c["retrained"]["r2_unseen"], float)[mi, :, OUT]
                ref = np.asarray(F[run][probe][mode]["r2"]["unseen"], float)
                if not (np.isfinite(mine).all() and np.isfinite(ref).all()):
                    any_nonfinite = True
                    dmax = float("inf")
                else:
                    dmax = float(np.abs(mine - ref).max())
                    worst = max(worst, dmax)
                rows.append({"run": run, "probe": probe, "mode": mode, "max_abs_diff_over_steps": dmax})
    if any_nonfinite:
        worst = float("inf")
    return {"max_abs_diff": worst, "tol": tol, "pass": bool(not any_nonfinite and np.isfinite(worst) and worst <= tol), "n_comparisons": len(rows) * 12, "rows": rows}


# ------------------------------------------------------------------------------------------------ spatial maps
def spatial_maps(cfg, ctx, models, sp, pooled, run):
    """006 transfer probe applied to every patch token of the stored out-node latents. sp: npz arrays rows, enc (n,13,P,d), tf/ol (n,12,P,d), frames. Returns dict (values rounded to 5 decimals)."""
    from exp002 import directions as D
    from exp002 import probes as PR
    tol = cfg["impl"]["spatial_assert_tol"]
    n, _, P, d = sp["tf"].shape
    side = int(round(P ** 0.5))
    assert side * side == P
    srcs = {"encoder_real": np.asarray(sp["enc"])[:, 1:13], "teacher_forced": np.asarray(sp["tf"]), "open_loop": np.asarray(sp["ol"])}
    out = {"rows": [int(i) for i in sp["rows"]], "grid": side, "steps": list(range(1, 13)), "units": "probe prediction of log area ratio (mean over 5 probe seeds)", "sources": {}, "checks": {}}
    meta_rows = [ctx.rows[int(i)] for i in sp["rows"]]
    out["episodes"] = [{"cache_row": int(i), "level": r["level"], "rank_in_level": int(r["rank_in_level"]), "nominal_log_area": float(r["nominal_log_area"])} for i, r in zip(sp["rows"], meta_rows)]
    d_lat, d_pr = 0.0, 0.0
    for name, arr in srcs.items():
        x = arr.astype(np.float32)                                                         # fp16 stored -> float32 (same values the pooling saw)
        flat = x.reshape(-1, d)
        per_seed = np.stack([D.ridge_predict(m, flat) for m in models])                    # (S, n*12*P)
        patch = per_seed.reshape(len(models), n, 12, P)
        out["sources"][name] = np.round(patch.mean(0).reshape(n, 12, side, side), 5)
        # assertion b: patch mean of the patch predictions == prediction of the pooled feature
        pooled_x = PR.pool(x)                                                              # (n,12,d)
        ps = np.stack([D.ridge_predict(m, pooled_x.reshape(-1, d)) for m in models]).reshape(len(models), n, 12)
        d_pr = max(d_pr, float(np.abs(patch.mean(-1) - ps).max()))
        if name in ("teacher_forced", "open_loop"):
            mi = MODES.index(name)
            ref = np.stack([pooled[int(i), mi, :, OUT] for i in sp["rows"]])               # (n,12,d) stored pooled out node
            d_lat = max(d_lat, float(np.abs(pooled_x - ref).max()))
    out["checks"] = {"max_abs_diff_pooled_patch_latent_vs_stored_pooled": d_lat, "tol_latent": tol["pooled_vs_patch_mean_latent"],
                     "max_abs_diff_patch_mean_pred_vs_pooled_pred": d_pr, "tol_pred": tol["probe_patch_mean_vs_pooled"],
                     "pass": bool(d_lat <= tol["pooled_vs_patch_mean_latent"] and d_pr <= tol["probe_patch_mean_vs_pooled"])}
    if not out["checks"]["pass"]:
        raise B.CheckFailed("spatial map assertion failed for %s: %s" % (run, out["checks"]))
    return out


# ------------------------------------------------------------------------------------------------ driver
def load_inputs(out_dir):
    d = Path(out_dir)
    rows = B.read_json(d / "data" / "episodes.json")
    pooled_tokens = np.load(d / "data" / "pooled_tokens.npy")
    return rows, pooled_tokens


def analyze(cfg, cfg2, paths, smoke, runs=None):
    """Full CPU analysis. Returns the results dict (not yet written). Raises CheckFailed (nothing is written by this function)."""
    t0 = time.time()
    od = B.out_dir(paths, smoke)
    runs = runs or ([B.run_name(*B.parse_run(s)) for s in cfg["impl"]["smoke"]["runs"]] if smoke else B.run_names(cfg))
    rows, pooled_tokens = load_inputs(od)
    ctx = Ctx(cfg, cfg2, rows)
    log("analyze: %d rows (train %d, test %d), runs %s" % (ctx.E, ctx.Etr, ctx.Ete, runs))
    models = fit_transfer(ctx, pooled_tokens)
    res = {"cells": {"retrained": {}, "fixed_ruler": {}, "transfer": {}}, "mode_diff": {"retrained": {}, "fixed_ruler": {}, "transfer": {}}, "node_diff": {"retrained": {}, "fixed_ruler": {}}}
    metas, check3, spatial, timing = {}, {}, {}, {}
    run_cubes = {}
    for run in runs:
        ed = od / "extract" / run
        if not (ed / "DONE").exists():
            raise FileNotFoundError("%s/DONE missing: run extract first" % ed)
        meta = B.read_json(ed / "meta.json")
        metas[run] = meta
        pooled = np.load(ed / "pooled.npy", mmap_mode="r")
        assert pooled.shape[:3] == (ctx.E, len(MODES), 12) and pooled.shape[3] == len(NODES), pooled.shape
        c3 = check3_from_pooled(pooled, cfg["checks"]["step1_ol_eq_tf_abs_tol"])
        check3[run] = c3
        if not c3["pass"]:
            raise B.CheckFailed("check 3 failed for %s: %s" % (run, c3))
        t1 = time.time()
        cr = retrained_cube(ctx, pooled)
        t2 = time.time()
        cf = fixed_ruler_cube(ctx, pooled)
        t3 = time.time()
        ct = transfer_cube(ctx, pooled, models)
        timing[run] = {"retrained_s": t2 - t1, "fixed_ruler_s": t3 - t2, "transfer_s": time.time() - t3}
        dd = {"retrained": cr.to_dict(True), "fixed_ruler": cf.to_dict(True), "transfer": ct.to_dict(False)}
        run_cubes[run] = dd
        for kind, d in dd.items():
            res["cells"][kind][run] = d
            md, nd = derived(d) if kind != "transfer" else (derived_single(d), None)
            res["mode_diff"][kind][run] = md
            if nd is not None:
                res["node_diff"][kind][run] = nd
        if (ed / "spatial.npz").exists() and cfg["spatial_maps"]["enabled"]:
            sp = np.load(ed / "spatial.npz")
            spatial[run] = spatial_maps(cfg, ctx, models, sp, pooled, run)
        log("analyze: %s done (%.0fs)" % (run, time.time() - t1))
    # check 4
    if smoke:
        check4 = {"status": "not_checked_smoke", "reason": "smoke rows differ from the 006 rows"}
    else:
        r6 = B.read_json(paths["ref006"])
        check4 = check4_vs_006(cfg, r6, run_cubes, cfg["checks"]["reproduce_006_r2_abs_tol"])
        check4["status"] = "pass" if check4["pass"] else "fail"
        check4["results006_sha256"] = B.sha256_file(paths["ref006"])
        if not check4["pass"]:
            raise B.CheckFailed("check 4 (reproduction of 006) failed: max abs diff %g > %g" % (check4["max_abs_diff"], check4["tol"]))
    # seed summaries per condition
    summ = {"retrained": {}, "fixed_ruler": {}, "transfer": {}, "mode_diff": {}, "node_diff": {}}
    for cond in cfg["conditions"]:
        rs = [B.run_name(cond, s) for s in cfg["train_seeds"] if B.run_name(cond, s) in run_cubes]
        if not rs:
            continue
        for kind in ("retrained", "fixed_ruler", "transfer"):
            summ[kind][cond] = {m: seed_stats([run_cubes[r][kind][m] for r in rs]) for m in SCALARS + ["level_mean_pred"]}
            summ["mode_diff"].setdefault(kind, {})[cond] = {dn: {m: seed_stats([res["mode_diff"][kind][r][dn][m] for r in rs]) for m in SCALARS} for dn in DIFFS}
            if kind != "transfer":
                summ["node_diff"].setdefault(kind, {})[cond] = {m: seed_stats([res["node_diff"][kind][r][m] for r in rs]) for m in SCALARS}
        summ.setdefault("train_runs_used", {})[cond] = rs
    res.update({"seed_summary": summ, "check3_all_rows": check3, "check4_reproduce_006": check4, "spatial_maps": spatial, "extract_meta": metas, "timing_analyze_s": timing,
                "analyze_total_s": time.time() - t0})
    res["axes"] = {"modes": MODES, "steps": ctx.steps, "nodes": NODES, "nodes_transfer": ["out"], "levels": ctx.levels, "roles": ROLES, "node_diff_labels": ["%s->%s" % (NODES[i], NODES[i + 1]) for i in range(len(NODES) - 1)],
                   "level_true_log_area": [float(np.log(cfg2["data_impl"]["area_ratio"][l])) for l in ctx.levels], "probe_seeds": ctx.seeds}
    res["data_facts"] = {"n_rows": ctx.E, "n_probe_train_rows": ctx.Etr, "n_test_rows": ctx.Ete, "test_rows_per_level": {l: int((ctx.lvl_idx == i).sum()) for i, l in enumerate(ctx.levels)},
                         "common_label_variance_all_test_episodes": ctx.var_all}
    return res


def derived_single(d):
    """transfer cube has one node: only the mode differences."""
    md = {}
    for name, (a, b) in DIFFS.items():
        ia, ib = MODES.index(a), MODES.index(b)
        md[name] = {m: d[m][ia] - d[m][ib] for m in SCALARS}
    return md
