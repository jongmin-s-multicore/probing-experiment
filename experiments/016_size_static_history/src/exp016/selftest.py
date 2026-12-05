"""CPU self-test of experiment 016 on SYNTHETIC data. Numbers printed here are NOT results.
A verdict rules (boundaries, thresholds read from config, seeds, baselines wording)      B numerics (ridge / cross-fit / poly2 / mask5 / bootstrap / permutation)
C leave-one-level-out (structure, no label peeking, level fingerprint planted)           D S1 planted worlds (no info -> D ~ 0, info -> D > 0, early window, null)
E S2 planted worlds (history gain, repeat, shuffle, capacity, frame 0)                  F stage0 opens no representation + lock           G aggregate end to end (pilot / dirty / seed 0 only)
H pooling / meta bundle / export / attempts / config checks / notebook guard"""
from __future__ import annotations

import copy
import importlib.util
import shutil
import tempfile
import traceback
from pathlib import Path

import numpy as np

from . import base as B
from . import data as D
from . import lib as L
from . import stages as S

REC = {"pass": [], "fail": []}


def check(name, cond, detail=""):
    (REC["pass"] if cond else REC["fail"]).append(name)
    print("  [%s] %s %s" % ("ok" if cond else "FAIL", name, detail))


def _raises(f, exc=Exception):
    try:
        f()
    except exc:
        return True
    return False


# ------------------------------------------------------------------------------------------------ synthetic world
def make_world(cfg, cfg2, rep_kind, seed=0, d=24, snr=1.5):
    """Returns (ctx, reps dict) on the real row layout (1800 rows) with synthetic content.
    mask: late frames log area = 6 + 0.6 s + eps_e + eps_ef (within-size sd ~0.8: area does not identify size), early frames log area = 6 + s + tiny noise (identifies size).
    rep_kind: 'noise' (independent of everything) | 'size' (per-frame independent size signal) | 'fingerprint' (per-level constant vector + noise, unrelated to size order)."""
    rng = np.random.RandomState(seed)
    rows = D.build_rows(cfg, cfg2)
    levels = list(cfg2["data"]["levels"])
    lv, s, role, part = D.row_arrays(rows, levels)
    E, nF = len(rows), len(cfg["data"]["cached_frames"])
    la = np.zeros((E, nF))
    ep_noise = rng.randn(E) * 0.6
    for i, f in enumerate(cfg["data"]["cached_frames"]):
        if f <= 3:
            la[:, i] = 6.0 + s + rng.randn(E) * 0.03
        else:
            la[:, i] = 6.0 + 0.6 * s + ep_noise + rng.randn(E) * 0.5
    lw = 4.0 + 0.3 * la + rng.randn(E, nF) * 0.2
    lh = 4.2 + 0.25 * la + rng.randn(E, nF) * 0.2
    raw = np.stack([np.exp(la), np.exp(lw), np.exp(lh)], -1)
    meta = {"mask_raw": raw, "actions": None, "pixel16": None, "rows": None, "meta": None, "missing": []}
    ctx = S.Ctx(cfg, cfg2, meta)
    return ctx, make_rep(ctx, rep_kind, rng, d, snr)


def make_rep(ctx, rep_kind, rng, d=24, snr=1.5):
    E, nF = ctx.M5.shape[0], ctx.M5.shape[1]
    if rep_kind == "noise":
        return rng.randn(E, nF, d)
    if rep_kind == "size":
        proj = rng.randn(d)
        sig = (ctx.s[:, None, None] * proj[None, None, :]) * snr
        return sig + rng.randn(E, nF, d)
    if rep_kind == "fingerprint":
        fp = rng.randn(len(ctx.levels), d) * 3.0
        return fp[ctx.lv][:, None, :] + rng.randn(E, nF, d) * 0.3
    raise ValueError(rep_kind)


def small_cfg(cfg, **over):
    c = copy.deepcopy(cfg)
    c["success"]["s1"]["bootstrap"]["n"] = 60
    c["success"]["s2"]["bootstrap"]["n"] = 60
    c["controls"]["perm_null"]["n"] = 3
    c["readout"]["s2"]["window_dim"] = 16
    c["readout"]["s2"]["window_dim_sensitivity"] = [8, 32]
    c["readout"]["ridge_alpha_grid"] = [1.0, 10.0, 100.0, 1000.0]
    for k, v in over.items():
        c[k] = v
    return c


# ------------------------------------------------------------------------------------------------ A
def t_verdict(cfg):
    print("A  verdict rules")
    thr = float(cfg["success"]["s1"]["threshold"])
    check("config thresholds: S1 0.03, S2 0.03 (user-confirmed)", thr == 0.03 and cfg["success"]["s2"]["threshold"] == 0.03)
    seeds = [0, 1, 2]
    ok = {0: 0.05, 1: 0.04, 2: 0.06}
    J = lambda per, dm=None, lo=0.01, t=thr, base=None, **kw: L.judge_s1(per, (np.mean([v for v in per.values() if v is not None]) if dm is None else dm), lo, lo + 0.1, t, seeds, base if base is not None else {"pred_rand": 0.0, "enc_rand": 0.0}, **kw)
    r = J(ok)
    check("all conditions met -> criterion_met, wording allowed", r["status"] == L.MET and r["detection_wording_allowed"] is True)
    check("D_S1 exactly at threshold is met (>=)", J({0: thr, 1: thr, 2: thr}, thr)["status"] == L.MET)
    check("D_S1 just below threshold is not met", J({0: 0.0299, 1: 0.0299, 2: 0.0299}, 0.0299)["status"] == L.NOT_MET)
    check("CI lower exactly 0 is not met (strict >)", J(ok, lo=0.0)["status"] == L.NOT_MET and J(ok, lo=0.0)["conditions"]["ci_lo_gt_0"] is False)
    check("CI lower slightly above 0 is met", J(ok, lo=1e-9)["status"] == L.MET)
    check("one seed with D == 0 is not met (all seeds must be > 0) although the mean passes", J({0: 0.0, 1: 0.07, 2: 0.07}, 0.0467)["status"] == L.NOT_MET)
    check("one seed negative -> not met", J({0: -0.01, 1: 0.1, 2: 0.1}, 0.0633)["status"] == L.NOT_MET)
    check("threshold is an argument: D 0.04 passes at 0.03 and fails at 0.05", J({0: 0.04, 1: 0.04, 2: 0.04}, 0.04)["status"] == L.MET and J({0: 0.04, 1: 0.04, 2: 0.04}, 0.04, t=0.05)["status"] == L.NOT_MET)
    check("seed 0 only -> not_evaluable, exploratory value kept", J({0: 0.2, 1: None, 2: None}, 0.2)["status"] == L.NOT_EVAL and J({0: 0.2, 1: None, 2: None}, 0.2)["exploratory_per_seed_D"] == {"0": 0.2})
    check("NaN D -> not_evaluable", J({0: 0.05, 1: float("nan"), 2: 0.05}, 0.05)["status"] == L.NOT_EVAL)
    check("NaN CI -> not_evaluable", J(ok, lo=float("nan"))["status"] == L.NOT_EVAL)
    rb = J(ok, base={"pred_rand": 0.03, "enc_rand": 0.0})
    check("report-only baseline at the threshold (>= 0.03) -> still met but wording not allowed, reading has no detection word", rb["status"] == L.MET and rb["detection_wording_allowed"] is False and "검출" not in rb["reading"] and rb["baselines_at_or_above_threshold"] == ["pred_rand"])
    rb2 = J(ok, base={"pred_rand": 0.0299, "enc_rand": 0.0})
    check("baseline just below the threshold -> wording allowed", rb2["detection_wording_allowed"] is True)
    check("missing baseline (e.g. actions) is listed, does not block the verdict", J(ok, base={"pred_rand": 0.0, "actions": None})["baselines_not_available"] == ["actions"] and J(ok, base={"pred_rand": 0.0, "actions": None})["status"] == L.MET)
    check("no reading of any S1 branch contains the detection word", all("검출" not in J(p, m, **k)["reading"] for p, m, k in (({0: .05, 1: .05, 2: .05}, .05, {}), ({0: 0., 1: .05, 2: .05}, .04, {}), ({0: .05, 1: None, 2: None}, .05, {}))))
    s = L.judge_s2(0.03, 0.001, 0.1, 0.03, {"enc_rand": 0.0, "repeat_dino": -0.2})
    check("S2: D at threshold with CI lower > 0 -> met", s["status"] == L.MET and s["detection_wording_allowed"] is True)
    check("S2: D 0.0299 -> not met; CI lower 0 -> not met", L.judge_s2(0.0299, 0.01, 0.1, 0.03, {})["status"] == L.NOT_MET and L.judge_s2(0.05, 0.0, 0.1, 0.03, {})["status"] == L.NOT_MET)
    check("S2: threshold is an argument", L.judge_s2(0.04, 0.01, 0.1, 0.05, {})["status"] == L.NOT_MET)
    check("S2: random-init encoder analog >= threshold -> wording not allowed", L.judge_s2(0.1, 0.01, 0.2, 0.03, {"enc_rand": 0.05, "repeat_dino": -0.1})["detection_wording_allowed"] is False)
    check("S2: NaN -> not_evaluable", L.judge_s2(float("nan"), 0.0, 0.1, 0.03, {})["status"] == L.NOT_EVAL)


# ------------------------------------------------------------------------------------------------ B
def t_numerics(cfg):
    print("B  numerics")
    rng = np.random.RandomState(1)
    X, y, Xt = rng.randn(60, 7), rng.randn(60), rng.randn(11, 7)
    al = np.array([0.1, 3.0, 50.0])
    pr = L.predict_path(L.ridge_path(L.ss_of(X, y)), Xt, al)
    ref = []
    xm, ym = X.mean(0), y.mean()
    for a in al:
        w = np.linalg.solve((X - xm).T @ (X - xm) + a * np.eye(7), (X - xm).T @ (y - ym))
        ref.append(ym + (Xt - xm) @ w)
    check("ridge via sufficient statistics + eigh == direct solve (all alphas)", np.allclose(pr, np.array(ref).T, atol=1e-9))
    g = np.arange(10, 25)
    sub = L.ss_sub(L.ss_of(X, y), L.ss_of(X[g], y[g]))
    rest = np.setdiff1d(np.arange(60), g)
    check("Gram subtraction == fit on the remaining rows", np.allclose(L.predict_path(L.ridge_path(sub), Xt, al), L.predict_path(L.ridge_path(L.ss_of(X[rest], y[rest])), Xt, al), atol=1e-8))
    labels = np.repeat(np.arange(5), 12)
    k, oof, _, _, allo = L.crossfit(X, y, L.groups_of(labels), al)
    exp = np.zeros((60, 3))
    for gi in range(5):
        te = np.where(labels == gi)[0]
        tr = np.where(labels != gi)[0]
        exp[te] = L.predict_path(L.ridge_path(L.ss_of(X[tr], y[tr])), X[te], al)
    check("cross-fit == explicit leave-group-out loop; alpha = argmin out-of-group MSE", np.allclose(allo, exp, atol=1e-8) and k == int(np.argmin(((exp - y[:, None]) ** 2).mean(0))))
    P = L.poly2(rng.randn(5, 5))
    check("poly2: 5 -> 20 columns, includes squares and all cross products", P.shape == (5, 20))
    Z = rng.randn(4, 5)
    P = L.poly2(Z)
    check("poly2 columns: linear, then z_i z_j for i<=j", np.allclose(P[:, 5], Z[:, 0] ** 2) and np.allclose(P[:, 6], Z[:, 0] * Z[:, 1]) and np.allclose(P[:, -1], Z[:, 4] ** 2))
    raw = np.abs(rng.randn(6, 3)) * 100 + 5
    try:
        spec = importlib.util.spec_from_file_location("probes002", str(B.EXP002_DIR / "src" / "exp002" / "probes.py"))
        txt = Path(spec.origin).read_text(encoding="utf-8")
        ns = {}
        i = txt.index("def mask_baseline_features")
        exec("import numpy as np\n" + txt[i:].split("\n\n\n")[0], ns)
        check("mask5 == exp002.probes.mask_baseline_features (source copied, not imported)", np.allclose(ns["mask_baseline_features"](raw), L.mask5(raw)))
    except Exception as e:                                  # pragma: no cover
        check("mask5 == exp002 mask_baseline_features", False, repr(e))
    lv = np.repeat(np.arange(9), 100)
    ix = L.strat_boot_indices(lv, 30, 5)
    check("stratified bootstrap keeps 100 draws inside every level, deterministic", ix.shape == (30, 900) and all((lv[ix[b]] == lv).all() for b in range(30)) and np.array_equal(ix, L.strat_boot_indices(lv, 30, 5)) and not np.array_equal(ix, L.strat_boot_indices(lv, 30, 6)))
    s = np.repeat(np.linspace(-1, 1, 9), 100)
    pred = s + rng.randn(900) * 0.3
    e = L.sse_ep(s, pred)
    sst = L.sst_ep(s, 1)
    check("R2 from per-episode SSE == direct R2", abs(L.r2_from(e, sst) - (1 - ((s - pred) ** 2).sum() / ((s - s.mean()) ** 2).sum())) < 1e-12)
    check("bootstrap with identity indices reproduces the point estimate", abs(L.boot_r2(e, sst, np.arange(900)[None, :])[0] - L.r2_from(e, sst)) < 1e-12)
    key = rng.randn(900)
    sp, b = L.stratified_perm_labels(s, key, 10, np.random.RandomState(3))
    check("area-bin permutation: label multiset preserved inside every bin, labels actually moved", all(np.allclose(np.sort(s[b == g]), np.sort(sp[b == g])) for g in np.unique(b)) and (sp != s).mean() > 0.3)
    sp2, _ = L.stratified_perm_labels(s, key, 10, np.random.RandomState(3))
    check("permutation deterministic given the seed", np.array_equal(sp, sp2))


# ------------------------------------------------------------------------------------------------ C
def t_lolo(cfg, cfg2):
    print("C  leave-one-level-out")
    c = small_cfg(cfg)
    ctx, rep = make_world(c, cfg2, "noise", seed=1)
    lolo = ctx.protos["lolo"]
    tst = np.arange(900, 1800)
    ok = len(lolo) == 9 and all(len(set(ctx.lv[f["test"]])) == 1 and ctx.lv[f["test"]][0] not in set(ctx.lv[f["train"]]) and np.intersect1d(f["train"], f["test"]).size == 0 for f in lolo)
    check("9 folds; every fold holds out exactly one level, its rows are absent from training", ok)
    check("training rows of every lolo fold are test-part rows of the other 8 levels (700..: no train-part rows)", all(f["train"].min() >= 900 and len(f["train"]) == 800 for f in lolo))
    check("lolo test sets partition the 900 test rows", np.array_equal(np.sort(np.concatenate([f["test"] for f in lolo])), tst))
    check("lolo inner groups = levels of the training rows (7.. 8 levels), none equal to the held-out level", all(set(f["inner"]) == set(ctx.lv[f["train"]]) and ctx.lv[f["test"][0]] not in set(f["inner"]) for f in lolo))
    gcv = ctx.protos["group_cv"]
    check("group_cv: 5 folds partition the test rows, 20 episodes of every level per fold", len(gcv) == 5 and np.array_equal(np.sort(np.concatenate([f["test"] for f in gcv])) , tst) and all(np.bincount(ctx.lv[f["test"]], minlength=9)[2] == 20 for f in gcv))
    check("group_cv: no row in both train and test; inner folds cover the train rows", all(np.intersect1d(f["train"], f["test"]).size == 0 and len(f["inner"]) == len(f["train"]) for f in gcv))
    t3 = ctx.protos["train3"][0]
    check("train3: train rows 0..899 (levels a060/ind/a160 only) -> test rows 900..1799", t3["train"].max() == 899 and set(ctx.lv[t3["train"]]) == {2, 4, 6} and t3["test"].min() == 900)
    # no label peeking: changing the labels of the held-out level leaves the predictions for that level unchanged
    fps = ctx.fps(c["windows"]["late"])
    al = ctx.alphas()
    rep = make_rep(ctx, "size", np.random.RandomState(2))
    base = L.s1_run(rep, ctx.M5z, ctx.s, lolo, ctx.eval_rows, fps, al, 1e-3)
    s2 = ctx.s.copy()
    held = np.where(ctx.lv == 3)[0]
    held = held[held >= 900]
    s2[held] = np.random.RandomState(9).randn(len(held)) * 5
    alt = L.s1_run(rep, ctx.M5z, s2, lolo, ctx.eval_rows, fps, al, 1e-3)
    m = np.isin(ctx.eval_rows, held)
    check("held-out labels never enter the fit: predictions for the held-out level are identical when its labels are replaced", all(np.array_equal(base[k][m], alt[k][m]) for k in ("pm", "pmz", "pz")))
    check("... while other levels' predictions do change (their folds train on the altered labels)", not np.array_equal(base["pm"][~m], alt["pm"][~m]))
    seen = []
    L.s1_run(rep, ctx.M5z, ctx.s, lolo, ctx.eval_rows, fps, al, 1e-3, spy=lambda f: seen.append((tuple(sorted(set(ctx.lv[f["train"]]))), tuple(sorted(set(ctx.lv[f["test"]]))))))
    check("spy: every fit call has train levels = 8 others, test level = 1", len(seen) == 9 and all(len(a) == 8 and len(b) == 1 and b[0] not in a for a, b in seen))
    # planted level fingerprint
    fpr = make_rep(ctx, "fingerprint", np.random.RandomState(4))
    ex = {}
    for nm in ("lolo", "group_cv"):
        pr = L.s1_run(fpr, ctx.M5z, ctx.s, ctx.protos[nm], ctx.eval_rows, fps, al, 1e-3)
        sst = L.sst_ep(ctx.s_eval, len(fps))
        ex[nm] = L.r2_from(L.sse_ep(ctx.s_eval, pr["pmz"]), sst) - L.r2_from(L.sse_ep(ctx.s_eval, pr["pm"]), sst)
    check("level-fingerprint representation: large excess under episode CV (%.2f) but not under lolo (%.2f)" % (ex["group_cv"], ex["lolo"]), ex["group_cv"] > 0.2 and ex["lolo"] < 0.05)


# ------------------------------------------------------------------------------------------------ D
def t_s1_worlds(cfg, cfg2):
    print("D  S1 planted worlds")
    c = small_cfg(cfg)
    ctx, rep_n = make_world(c, cfg2, "noise", seed=3)
    rng = np.random.RandomState(7)
    reps = {"enc_dino": make_rep(ctx, "noise", rng), "enc_rand": make_rep(ctx, "noise", rng)}
    for k in (0, 1, 2):
        reps["pred_b_s%d" % k] = make_rep(ctx, "noise", rng)
        reps["pred_rand_s%d" % k] = make_rep(ctx, "noise", rng)
    rec, arrs = S.s1_compute(ctx, c, reps, [0, 1, 2], 80, 3, smoke=False)
    d0 = rec["D"]["lolo"]
    check("no size information in any representation: |D_S1| small (%.4f), every seed |D_k| < 0.03" % d0["D_mean_over_seeds"], abs(d0["D_mean_over_seeds"]) < 0.02 and all(abs(v["D"]) < 0.03 for v in d0["per_seed"].values()))
    check("... and its CI contains 0", d0["ci_lo"] <= 0 <= d0["ci_hi"])
    check("mask-only R2 is well below 1 in the late window (area does not identify size; planted)", rec["runs"]["pred_b_s0"]["late"]["lolo"]["r2_M"] < 0.6)
    check("early window: mask R2 ~ 1 (planted size-identifying area), excess ~ 0", rec["runs"]["pred_b_s0"]["early"]["lolo"]["r2_M"] > 0.8 and abs(rec["runs"]["pred_b_s0"]["early"]["lolo"]["excess"]) < 0.05)
    # info only in the trained predictor
    reps2 = dict(reps)
    for k in (0, 1, 2):
        reps2["pred_b_s%d" % k] = make_rep(ctx, "size", rng, snr=0.8)
    rec2, _ = S.s1_compute(ctx, c, reps2, [0, 1, 2], 80, 3)
    d2 = rec2["D"]["lolo"]
    check("size signal planted only in the (b) representations: D_S1 > 0.1 (%.3f), every seed > 0, CI lower > 0" % d2["D_mean_over_seeds"], d2["D_mean_over_seeds"] > 0.1 and all(v["D"] > 0 for v in d2["per_seed"].values()) and d2["ci_lo"] > 0)
    check("baselines (random-init predictor, random-init encoder) stay ~0 there", rec2["baselines_excess_lolo_late"]["pred_rand"] < 0.03 and rec2["baselines_excess_lolo_late"]["enc_rand"] < 0.03)
    check("by-role and by-level tables present", set(rec2["runs"]["pred_b_s0"]["late"]["lolo"]["by_role"]) == {"trained", "interp", "extrap"} and len(rec2["runs"]["pred_b_s0"]["late"]["lolo"]["by_level_mse_gain_over_var_s"]) == 9)
    nl = rec2["perm_null"]["by_representation"]
    check("permutation null: planted excess far above the null (p small), null mean ~ 0", nl["pred_b_s0"]["observed_excess"] > nl["pred_b_s0"]["null_q95"] and abs(nl["pred_b_s0"]["null_mean"]) < 0.05)
    # same info in both -> D ~ 0 although both have excess
    reps3 = dict(reps2)
    for k in (0, 1, 2):
        reps3["pred_rand_s%d" % k] = reps2["pred_b_s%d" % k]
    rec3, _ = S.s1_compute(ctx, c, reps3, [0, 1, 2], 60, 0)
    check("identical information in (b) and random-init: D == 0 exactly, baseline excess large (wording rule triggers)", abs(rec3["D"]["lolo"]["D_mean_over_seeds"]) < 1e-12 and rec3["baselines_excess_lolo_late"]["pred_rand"] > 0.1)
    v = L.judge_s1({0: rec3["D"]["lolo"]["per_seed"]["0"]["D"], 1: 0.05, 2: 0.05}, 0.04, 0.01, 0.1, 0.03, [0, 1, 2], rec3["baselines_excess_lolo_late"])
    check("...and that baseline blocks the wording in the verdict function", v["detection_wording_allowed"] is False)
    # determinism
    rec4, _ = S.s1_compute(ctx, c, reps2, [0, 1, 2], 80, 3)
    check("deterministic (same config seeds -> same D, same CI, same null)", rec4["D"]["lolo"]["D_mean_over_seeds"] == rec2["D"]["lolo"]["D_mean_over_seeds"] and rec4["D"]["lolo"]["ci_lo"] == rec2["D"]["lolo"]["ci_lo"]
          and rec4["perm_null"]["by_representation"]["enc_dino"]["null_mean"] == rec2["perm_null"]["by_representation"]["enc_dino"]["null_mean"])
    # seed 0 only
    rec5, _ = S.s1_compute(ctx, c, {k: v for k, v in reps2.items() if not k.endswith(("_s1", "_s2"))}, [0], 40, 0)
    check("only seed 0: D block has one seed (aggregate will report not_evaluable)", list(rec5["D"]["lolo"]["per_seed"]) == ["0"])


# ------------------------------------------------------------------------------------------------ E
def make_s2_reps(ctx, kind, rng, d=24):
    """per-frame independent size signal (kind 'info'), mask-subspace-only (kind 'maskonly'), or noise."""
    E, nF = ctx.M5.shape[:2]
    if kind == "info":
        proj = rng.randn(d)
        return ctx.s[:, None, None] * proj[None, None, :] * 0.35 + rng.randn(E, nF, d)
    if kind == "maskonly":
        A = rng.randn(5, d)
        return ctx.M5z @ A + rng.randn(E, nF, d) * 0.01
    return rng.randn(E, nF, d)


def t_s2_worlds(cfg, cfg2):
    print("E  S2 planted worlds")
    c = small_cfg(cfg)
    ctx, _ = make_world(c, cfg2, "noise", seed=5)
    rng = np.random.RandomState(11)
    # frames 0..3 of the synthetic mask carry size; make frame 0 of 'info' strongly informative (positive control)
    info = make_s2_reps(ctx, "info", rng)
    info[:, 0, :] = ctx.s[:, None] * 2.0 + rng.randn(info.shape[0], info.shape[2]) * 0.1
    rec, arrs = S.s2_compute(ctx, c, {"enc_dino": info, "enc_rand": make_s2_reps(ctx, "noise", rng)}, 80)
    D_ = rec["D"]["lolo"]["D_S2"]
    g = rec["D"]["lolo"]["gains"]
    check("planted independent per-frame signal: DINO gain %.3f > mask gain %.3f, D_S2 %.3f > 0.03 with CI lower > 0" % (g["dino"], g["mask"], D_["D"]), g["dino"] > g["mask"] and D_["D"] > 0.03 and D_["ci_lo"] > 0)
    check("mask history gains too (planted independent frame noise): mask gain > 0.02", g["mask"] > 0.02)
    dc = rec["descriptive_controls_lolo"]
    check("repeat control: repeating the last frame H times gives ~0 gain (DINO %.3f, mask %.3f)" % (dc["repeat_dino_gain"], dc["repeat_mask_gain"]), abs(dc["repeat_dino_gain"]) < 0.05 and abs(dc["repeat_mask_gain"]) < 0.05)
    check("time shuffle: frames are exchangeable in the planted world, gain unchanged (|diff| < 0.05)", abs(dc["shuffle_dino_gain"] - g["dino"]) < 0.05)
    check("random-init encoder (noise) analog D is negative (no gain, mask gains)", rec["baselines_D_analog_lolo"]["enc_rand"]["D"] < 0.0)
    dims = {(fs, tag): v["reader_input_dims"] for fs in ("dino", "mask") for tag, v in rec["runs"][fs]["lolo"].items() if tag in ("H1", "H2", "H4")}
    check("capacity matched across H: reader input dimension is the same (<= r = 16) for H = 1, 2, 4 (DINO %s, mask %s)" % (dims[("dino", "H1")], dims[("mask", "H1")]),
          all(dims[("dino", t)] == [16] for t in ("H1", "H2", "H4")) and all(dims[("mask", t)] == [16] for t in ("H1", "H2", "H4")))
    f0 = rec["frame0_positive_control_r2_lolo"]
    check("frame-0 window (positive control): R2 near 1 for DINO (%.2f) and mask (%.2f)" % (f0["frame0_0"]["dino"], f0["frame0_0"]["mask"]), f0["frame0_0"]["dino"] > 0.85 and f0["frame0_0_8_9_10_11"]["dino"] > 0.85 and f0["frame0_0"]["mask"] > 0.8)
    check("single-frame table and sensitivity table written", len(rec["runs"]["dino"]["lolo"]) >= 8 + 3 and set(rec["sensitivity_reader_dim_D"]) == {"r8", "r32"})
    # mask-subspace world
    mo = make_s2_reps(ctx, "maskonly", rng)
    rec2, _ = S.s2_compute(ctx, c, {"enc_dino": mo, "enc_rand": make_s2_reps(ctx, "noise", rng)}, 80)
    d2 = rec2["D"]["lolo"]["D_S2"]
    check("DINO features that are a linear function of the mask features: D_S2 ~ 0 (%.3f), CI contains 0 or D < 0.03" % d2["D"], abs(d2["D"]) < 0.06 and (d2["ci_lo"] <= 0 or d2["D"] < 0.03))
    rec3, _ = S.s2_compute(ctx, c, {"enc_dino": mo, "enc_rand": make_s2_reps(ctx, "noise", rng)}, 80)
    check("deterministic", rec3["D"]["lolo"]["D_S2"]["D"] == rec2["D"]["lolo"]["D_S2"]["D"])
    wr = L.window_rep(np.arange(2 * 8 * 3, dtype=float).reshape(2, 8, 3), [4, 7], order=np.array([[1, 0], [0, 1]]))
    check("window_rep: shuffle order applied per row, plain order = concatenation", np.array_equal(wr[0], np.concatenate([np.arange(3) + 21, np.arange(3) + 12]).astype(float)) and np.array_equal(wr[1], np.concatenate([np.arange(3) + 24 + 12, np.arange(3) + 24 + 21]).astype(float)))


# ------------------------------------------------------------------------------------------------ F, G
def synth_paths(tmp, cfg):
    p = {"exp": tmp, "logs": tmp / "logs", "results_dir": tmp / "res", "cache004": tmp / "c4", "cache005": tmp / "c5", "cache016": tmp / "c16", "inputs010": tmp / "none.npz"}
    p["results_dir"].mkdir(parents=True, exist_ok=True)
    return p


def t_stage0_lock(cfg, cfg2):
    print("F  stage0 (no representation opened) and lock")
    tmp = Path(tempfile.mkdtemp(prefix="exp016_st0_"))
    try:
        c = small_cfg(cfg)
        ctx, _ = make_world(c, cfg2, "noise", seed=2)
        paths = synth_paths(tmp, c)
        md = D.meta_dir(paths)
        md.mkdir(parents=True)
        # build a 13-frame array where cached frames sit at their macro indices
        full = np.ones((1800, 13, 3), np.float32)
        for i, f in enumerate(c["data"]["cached_frames"]):
            full[:, f] = ctx.meta["mask_raw"][:, i]
        np.save(md / "mask_feat.npy", full)
        rec = S.stage0(c, cfg2, paths)
        check("stage0 ran with NO representation file anywhere (caches 004/005 do not exist)", rec is not None and rec["representations_opened"] is False and not paths["cache004"].exists())
        t = rec["table"]
        check("stage0 table: early frames mask R2 high, late frames lower (planted), by-role and by-level entries", t["per_frame"]["0"]["lolo"]["r2"] > 0.8 and t["per_frame"]["11"]["lolo"]["r2"] < 0.6 and set(t["windows"]["late"]["lolo"]["by_role"]) == {"trained", "interp", "extrap"}
              and len(t["windows"]["late"]["lolo"]["by_level_mse"]) == 9 and len(t["within_level_sd_log_area"]) == 9)
        check("mask_feat loaded at the cached macro frames (13-frame array -> 8)", np.allclose(D.load_meta(paths, c)["mask_raw"], ctx.meta["mask_raw"], atol=1e-3 * ctx.meta["mask_raw"].max()))
        check("lock: unchanged config -> no problem", S.lock_problems(c, paths) == [])
        c2 = copy.deepcopy(c)
        c2["success"]["s1"]["threshold"] = 0.05
        check("lock: threshold changed after stage0 -> preflight problem; --allow-config-change lets it pass", len(S.lock_problems(c2, paths)) == 1 and S.lock_problems(c2, paths, allow=True) == [])
        c3 = copy.deepcopy(c)
        c3["windows"]["late"] = [7, 8, 9, 10]
        c4 = copy.deepcopy(c)
        c4["pilot"] = False
        c5 = copy.deepcopy(c)
        c5["readout"]["s2"]["window_dim"] = 32
        check("lock: window definition and reader capacity are inside the lock, the pilot flag is not", len(S.lock_problems(c3, paths)) == 1 and len(S.lock_problems(c5, paths)) == 1 and S.lock_problems(c4, paths) == [])
        check("lock: missing stage0.json is a problem", len(S.lock_problems(c, synth_paths(Path(tempfile.mkdtemp(prefix="exp016_nolock_")), c))) == 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def write_s_json(rd, cfg, seeds, D_by_seed, ci_lo=0.01, base=None, s2D=0.06, s2lo=0.02, s2base=None, lock=None, smoke=False):
    base = {"pred_rand": 0.0, "enc_rand": 0.0, "pixel16": 0.0, "early_window_b": 0.0} if base is None else base
    per = {str(k): {"excess_b": 0.1, "excess_rand": 0.1 - D_by_seed[k], "D": D_by_seed[k], "ci_lo": ci_lo, "ci_hi": 1.0} for k in seeds}
    dm = float(np.mean([D_by_seed[k] for k in seeds]))
    s1 = {"stage": "analyze_s1", "smoke": smoke, "seeds_present": list(seeds), "D": {"lolo": {"per_seed": per, "D_mean_over_seeds": dm, "ci_lo": ci_lo, "ci_hi": dm + 0.1, "seeds": list(seeds)}}, "baselines_excess_lolo_late": base,
          "representation_status": {}, "actions_available": False, "pixel16_available": True, "lock_sha256": lock, "allow_config_change": False}
    s2b = {"enc_rand": {"D": 0.0}, "repeat_dino": {"D": -0.3}, "note": "x"} if s2base is None else s2base
    s2 = {"stage": "analyze_s2", "smoke": smoke, "D": {"lolo": {"D_S2": {"D": s2D, "ci_lo": s2lo, "ci_hi": s2D + 0.1}}}, "baselines_D_analog_lolo": s2b, "lock_sha256": lock, "allow_config_change": False}
    sfx = "_smoke" if smoke else ""
    B.write_json(s1, rd / ("s1%s.json" % sfx))
    B.write_json(s2, rd / ("s2%s.json" % sfx))


def t_aggregate(cfg, cfg2):
    print("G  aggregate end to end")
    tmp = Path(tempfile.mkdtemp(prefix="exp016_agg_"))
    try:
        c = small_cfg(cfg)
        c["pilot"] = True  # explicit: the test must not depend on the real config's pilot value
        paths = synth_paths(tmp, c)
        B.write_json({"lock_sha256": B.lock_sha256(c), "created": "x"}, paths["results_dir"] / "stage0.json")
        rd = paths["results_dir"]
        write_s_json(rd, c, [0, 1, 2], {0: 0.05, 1: 0.04, 2: 0.06})
        r = S.aggregate(c, cfg2, paths)
        check("S1 and S2 met from planted numbers; interpretation null", r["s1"]["verdict"]["status"] == L.MET and r["s2"]["verdict"]["status"] == L.MET and r["interpretation"] is None)
        check("pilot true with reasons (config pilot flag true, results dir not the experiment dir); git_status_dirty / code_version / config_sha256 / environment recorded",
              r["pilot"] is True and any("pilot flag" in x for x in r["pilot_reasons"]) and "git_status_dirty" in r and "git_head" in r["code_version"] and len(r["config_sha256"]) == 64 and "python" in r["environment"] and r["release_checklist"]["pilot_is_false"] is False)
        c_hi = copy.deepcopy(c)
        c_hi["success"]["s1"]["threshold"] = 0.07
        c_hi["success"]["s2"]["threshold"] = 0.07
        B.write_json({"lock_sha256": B.lock_sha256(c_hi), "created": "x"}, rd / "stage0.json")
        r2 = S.aggregate(c_hi, cfg2, paths)
        check("thresholds are read from the config at aggregate time: 0.05 / 0.06 fail a 0.07 threshold (both criterion_not_met)", r2["s1"]["verdict"]["status"] == L.NOT_MET and r2["s2"]["verdict"]["status"] == L.NOT_MET and r2["s1"]["verdict"]["threshold"] == 0.07)
        B.write_json({"lock_sha256": B.lock_sha256(c), "created": "x"}, rd / "stage0.json")
        write_s_json(rd, c, [0], {0: 0.2})
        r3 = S.aggregate(c, cfg2, paths)
        v = r3["s1"]["verdict"]
        check("only train seed 0 present -> S1 not_evaluable, exploratory per-seed value reported, wording not allowed", v["status"] == L.NOT_EVAL and v["exploratory_per_seed_available"] == {"0": 0.2} and v["detection_wording_allowed"] is False)
        write_s_json(rd, c, [0, 1, 2], {0: 0.05, 1: 0.04, 2: 0.06}, base={"pred_rand": 0.031, "enc_rand": 0.0})
        r4 = S.aggregate(c, cfg2, paths)
        v = r4["s1"]["verdict"]
        check("criterion_met with random-init predictor excess 0.031 >= 0.03: wording not allowed, no detection word in reading", v["status"] == L.MET and v["detection_wording_allowed"] is False and "검출" not in v["reading"])
        write_s_json(rd, c, [0, 1, 2], {0: 0.05, 1: 0.04, 2: 0.06}, s2base={"enc_rand": {"D": 0.04}, "repeat_dino": {"D": -0.3}})
        r5 = S.aggregate(c, cfg2, paths)
        check("S2: random-init encoder analog 0.04 >= 0.03 blocks the wording", r5["s2"]["verdict"]["status"] == L.MET and r5["s2"]["verdict"]["detection_wording_allowed"] is False)
        B.write_json({"lock_sha256": "stale", "created": "x"}, rd / "stage0.json")
        r6 = S.aggregate(c, cfg2, paths)
        check("stage0 lock mismatch is recorded as a pilot reason", r6["pilot"] is True and any("stage0" in x for x in r6["pilot_reasons"]) and r6["stage0"]["lock_matches_current_config"] is False)
        (rd / "s1.json").unlink()
        r7 = S.aggregate(c, cfg2, paths)
        check("missing s1.json -> S1 not_evaluable (S2 still judged)", r7["s1"]["verdict"]["status"] == L.NOT_EVAL and r7["s2"]["verdict"]["status"] in (L.MET, L.NOT_MET))
        sm = S.pilot_reasons(c, B.default_results_dir(), {"s1": {"smoke": True}, "s2": None}, True)
        check("pilot reasons: smoke outputs and config flag", any("smoke" in x for x in sm) and any("pilot flag" in x for x in sm))
        c_f = copy.deepcopy(c)
        c_f["pilot"] = False
        check("pilot flag false in a config copy: no 'pilot flag' reason, but smoke / non-default results dir still give reasons",
              not any("pilot flag" in x for x in S.pilot_reasons(c_f, B.default_results_dir(), {"s1": {"smoke": True}, "s2": None}, True)) and any("smoke" in x for x in S.pilot_reasons(c_f, B.default_results_dir(), {"s1": {"smoke": True}, "s2": None}, True)) and any("results dir" in x for x in S.pilot_reasons(c_f, rd, {"s1": {"smoke": False}, "s2": {"smoke": False}}, True)))
        check("pilot false only when config false, default results dir, no smoke, stage0 ok", S.pilot_reasons(c_f, B.default_results_dir(), {"s1": {"smoke": False}, "s2": {"smoke": False}}, True) == [])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ H
def t_io(cfg, cfg2):
    print("H  pooling / meta / export / attempts / config / notebook")
    tmp = Path(tempfile.mkdtemp(prefix="exp016_io_"))
    try:
        rng = np.random.RandomState(0)
        a = np.lib.format.open_memmap(tmp / "f.npy", mode="w+", dtype=np.float16, shape=(7, 8, 196, 384))
        a[:] = rng.randn(7, 8, 196, 384).astype(np.float16)
        a.flush()
        out = D.pool_full(tmp / "f.npy", tmp / "p" / "f.npy", (7, 8))
        check("patch mean pooling == float64 mean over the 196 tokens (fp16 input), shape (E,8,384) float32", out.shape == (7, 8, 384) and out.dtype == np.float32 and np.abs(out - np.asarray(a, np.float64).mean(2)).max() < 1e-4)
        check("pooled file is reused; wrong leading shape is refused", _raises(lambda: D.pool_full(tmp / "f.npy", tmp / "p" / "g.npy", (1800, 8)), ValueError) and np.array_equal(D.load_pooled({"pooled": tmp / "p" / "f.npy", "full": tmp / "none.npy"}), out))
        # meta
        c = cfg
        paths = synth_paths(tmp, c)
        md = D.meta_dir(paths)
        md.mkdir(parents=True)
        E = 5
        act = np.arange(E * 60 * 6, dtype=np.float32).reshape(E, 60, 6)
        np.save(md / "actions_raw.npy", act)
        mf = rng.rand(E, 13, 3).astype(np.float32) * 100 + 5
        np.save(md / "mask_feat.npy", mf)
        m = D.load_meta(paths, c)
        fr = c["data"]["cached_frames"]
        check("load_meta: mask_feat 13 -> cached frames; actions frame f = actions_raw[5f:5f+5] (30 cols)", np.allclose(m["mask_raw"], mf[:, fr]) and m["actions"].shape == (E, 8, 30) and np.array_equal(m["actions"][2, 5], act[2, 45:50].reshape(-1)) and m["pixel16"] is None and len(m["missing"]) == 1)
        # export arrays
        fu = (rng.rand(3, 13, 224, 224, 3) * 255).astype(np.uint8)
        C = {"frames_u8": fu, "mask_feat": mf[:3], "actions_raw": act[:3]}
        ex = D.export_meta_arrays(C, c, 16)
        ref = (fu[1, fr[5]].astype(np.float32) / 255.0).reshape(16, 14, 16, 14, 3).mean((1, 3))
        check("export_meta_arrays: pixel16 = 14x14 block mean of the cached frames, shape (E,8,16,16,3) fp16", ex["pixel16"].shape == (3, 8, 16, 16, 3) and ex["pixel16"].dtype == np.float16 and np.abs(ex["pixel16"][1, 5].astype(np.float32) - ref).max() < 2e-3)
        # attempts
        B.write_json({"stage:analyze_s1": 3}, paths["results_dir"] / "attempts.json")
        check("retry guard: 3 recorded failures -> refuses; other stage ok", _raises(lambda: B.attempts_check(c, paths, "stage:analyze_s1"), RuntimeError) and B.attempts_check(c, paths, "stage:stage0") == 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res = B.consistency_checks(cfg, cfg2)
    check("config consistency checks all pass on the real config.yaml", all(ok for _, ok, _ in res), str([n for n, ok, _ in res if not ok]))
    bad = copy.deepcopy(cfg)
    bad["success"]["s1"]["threshold"] = 0.1
    bad["windows"]["late"] = [7, 8, 9, 10]
    check("consistency checks fail when the threshold / window differ from the confirmed values", sum(1 for _, ok, _ in B.consistency_checks(bad, cfg2) if not ok) >= 2)
    check("config: seed, pilot explicit bool (value not asserted; the human flips it), all analysis seeds explicit", isinstance(cfg["pilot"], bool) and cfg["seed"] == 0 and cfg["success"]["s1"]["bootstrap"]["seed"] and cfg["controls"]["perm_null"]["seed"])
    check("config: train seeds [0,1,2]; extract seeds [1,2] only; random-init seed 1234 + seed", cfg["representations"]["train_seeds"] == [0, 1, 2] and cfg["extract"]["train_seeds"] == [1, 2] and cfg["representations"]["random_init_seed_base"] == 1234)
    src = D.rep_sources(cfg, {"cache004": Path("/a"), "cache005": Path("/b"), "cache016": Path("/c")})
    check("representation paths: seed 0 from the 005 caches, seeds 1, 2 from the 016 cache with the names `extract` writes",
          str(src["pred_b_s0"]["full"]) == "/b/feat_pred_out6.npy" and str(src["pred_rand_s0"]["full"]) == "/b/feat_pred_out6_rand.npy" and str(src["pred_b_s2"]["full"]) == "/c/feat_pred_out6_s2.npy"
          and str(src["pred_rand_s1"]["full"]) == "/c/feat_pred_out6_rand_s1.npy" and str(src["enc_dino"]["full"]) == "/a/enc/tokens_k12.npy")
    # extract dry run needs no GPU
    tmp2 = Path(tempfile.mkdtemp(prefix="exp016_ex_"))
    try:
        check("extract --dry-run (plan only, no torch, no GPU) returns None", S.extract(cfg, cfg2, synth_paths(tmp2, cfg), dry_run=True) is None and S.export_meta(cfg, cfg2, synth_paths(tmp2, cfg), dry_run=True) is None)
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)
    # notebook guard
    nb = Path(__file__).resolve().parents[2] / "colab" / "build_notebook.py"
    if nb.exists():
        txt = nb.read_text()
        check("notebook builder: APPROVED_EXTRACT_016 defaults to False and the extract cell is guarded", "APPROVED_EXTRACT_016 = False" in txt and "if not APPROVED_EXTRACT_016" in txt)
        check("notebook builder: GPU stage `extract` only (export_meta / analysis are CPU cells)", txt.count("run016('extract')") == 1 and txt.count("run016('export_meta')") == 1)
    else:
        REC["fail"].append("notebook builder missing")


def run(cfg, cfg2):
    for name, fn in (("A", lambda: t_verdict(cfg)), ("B", lambda: t_numerics(cfg)), ("C", lambda: t_lolo(cfg, cfg2)), ("D", lambda: t_s1_worlds(cfg, cfg2)), ("E", lambda: t_s2_worlds(cfg, cfg2)),
                     ("F", lambda: t_stage0_lock(cfg, cfg2)), ("G", lambda: t_aggregate(cfg, cfg2)), ("H", lambda: t_io(cfg, cfg2))):
        try:
            fn()
        except Exception:
            REC["fail"].append(name + " (exception)")
            traceback.print_exc()
    print("selftest summary: passed=%d failed=%d" % (len(REC["pass"]), len(REC["fail"])))
    if REC["fail"]:
        print("FAILED:", REC["fail"])
    return 1 if REC["fail"] else 0
