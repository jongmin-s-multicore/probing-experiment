"""Stages of experiment 016: check | export_meta | stage0 | extract | analyze_s1 | analyze_s2 | aggregate | selftest.
export_meta (CPU, Colab, 002 Q1 cache on Drive) : mask_feat / actions_raw / pixel16 / rows.json -> $EXP016_CACHE/meta/
stage0      (CPU)  : mask-feature-only R2 table. Opens NO representation. Freezes the windows / thresholds / protocols (lock hash) before analyze_s1 / analyze_s2.
extract     (GPU, approval)  : pred_out6 of the (b) checkpoints of train seeds 1, 2 (+ random-init predictors 1234 + seed), same rule as 005 `feat`; pooled files.
analyze_s1  (CPU)  : H016-S1 numbers (D_S1 per seed, bootstrap CI, controls, nulls).   analyze_s2 (CPU): H016-S2 numbers.
aggregate   (CPU)  : verdicts (criteria read from config) -> results.json (interpretation stays null)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from . import base as B
from . import data as D
from . import lib as L
from .base import log, read_json, write_json


# ------------------------------------------------------------------------------------------------ context
class Ctx:
    """Row table, labels, mask features. Holds NO representation (those are loaded per stage)."""

    def __init__(self, cfg, cfg2, meta):
        self.cfg = cfg
        self.levels = list(cfg2["data"]["levels"])
        self.rows = D.build_rows(cfg, cfg2)
        self.lv, self.s, self.role, self.part = D.row_arrays(self.rows, self.levels)
        self.n_train, self.n_test = int(cfg["data"]["n_train_rows"]), int(cfg["data"]["n_test_rows"])
        assert len(self.rows) == self.n_train + self.n_test
        self.eval_rows = np.arange(self.n_train, self.n_train + self.n_test)
        self.lv_eval, self.s_eval, self.role_eval = self.lv[self.eval_rows], self.s[self.eval_rows], self.role[self.eval_rows]
        self.frames = list(cfg["data"]["cached_frames"])
        self.pos = {f: i for i, f in enumerate(self.frames)}
        self.meta = meta
        self.M5 = self.M5z = None
        if meta is not None and meta.get("mask_raw") is not None:
            self.M5 = L.mask5(meta["mask_raw"])                                  # (E,8,5)
            mu, sd = self.M5.reshape(-1, 5).mean(0), self.M5.reshape(-1, 5).std(0)
            self.M5z = (self.M5 - mu) / np.where(sd < 1e-8, 1.0, sd)             # label-free global standardisation (conditioning only; poly2 span is shift/scale invariant)
        self.protos = L.make_protocols(self.lv, self.n_train, self.n_test, cfg["protocols"])

    def fps(self, frames):
        return [self.pos[int(f)] for f in frames]

    def alphas(self, smoke=False):
        a = [float(x) for x in self.cfg["readout"]["ridge_alpha_grid"]]
        return a[: int(self.cfg["smoke"]["max_alphas"])] if smoke else a


# ------------------------------------------------------------------------------------------------ stage 0
def stage0_table(ctx, cfg, smoke=False):
    """Mask-feature-only R2 (quadratic mask features, ridge 'stage2_ridge', NO representation). Per frame and per window; lolo / group_cv / train3; by role; within-level sd of log area."""
    lam = float(cfg["readout"]["s1"]["stage2_ridge"])
    out = {"per_frame": {}, "windows": {}, "within_level_sd_log_area": {}, "level_mean_log_area": {}}
    la = ctx.M5[..., 0]
    for L_i, lv in enumerate(ctx.levels):
        m = ctx.lv_eval == L_i
        out["within_level_sd_log_area"][lv] = {str(f): float(la[ctx.eval_rows][m][:, i].std()) for i, f in enumerate(ctx.frames)}
        out["level_mean_log_area"][lv] = {str(f): float(la[ctx.eval_rows][m][:, i].mean()) for i, f in enumerate(ctx.frames)}

    def table(fps):
        nfp = len(fps)
        sst = L.sst_ep(ctx.s_eval, nfp)
        res = {}
        for pname in ("lolo", "group_cv", "train3"):
            if pname == "train3" and not cfg["protocols"]["train3"]["enabled"]:
                continue
            pred = L.s1_mask_only(ctx.M5z, ctx.s, ctx.protos[pname], ctx.eval_rows, fps, lam)
            e = L.sse_ep(ctx.s_eval, pred)
            r = {"r2": L.r2_from(e, sst), "by_role": {ro: L.r2_from(e, sst, ctx.role_eval == ro) for ro in sorted(set(ctx.role_eval.tolist()))},
                 "by_level_mse": {lv: float(e[ctx.lv_eval == i].sum() / ((ctx.lv_eval == i).sum() * nfp)) for i, lv in enumerate(ctx.levels)}}
            res[pname] = r
        return res
    for i, f in enumerate(ctx.frames):
        out["per_frame"][str(f)] = table([i])
    for nm in ("early", "late"):
        out["windows"][nm] = {"frames": list(cfg["windows"][nm]), **table(ctx.fps(cfg["windows"][nm]))}
    return out


def stage0(cfg, cfg2, paths, dry_run=False, smoke=False):
    meta = D.load_meta(paths, cfg)
    log("stage0: mask-feature-only table (no representation is opened). mask_feat present=%s" % (meta["mask_raw"] is not None))
    if dry_run:
        return None
    if meta["mask_raw"] is None:
        raise FileNotFoundError("mask_feat.npy missing in %s: run `export_meta` (Colab, 002 Q1 cache) first. Missing: %s" % (D.meta_dir(paths), meta["missing"]))
    ctx = Ctx(cfg, cfg2, meta)
    tab = stage0_table(ctx, cfg, smoke)
    rec = {"stage": "stage0", "purpose": "fix window definitions and thresholds before any representation is opened", "representations_opened": False,
           "windows": {"late": cfg["windows"]["late"], "early": cfg["windows"]["early"], "s2_end_frame": cfg["windows"]["s2_end_frame"], "s2_H": cfg["windows"]["s2_H"], "s2_frame0_windows": cfg["windows"]["s2_frame0_windows"]},
           "thresholds": {"s1": cfg["success"]["s1"]["threshold"], "s2": cfg["success"]["s2"]["threshold"]},
           "lock_sections": B.LOCK_KEYS, "lock_sha256": B.lock_sha256(cfg), "config_sha256": B.config_sha256(cfg), "created": time.strftime("%F %T"),
           "code_version": B.code_version(), "table": tab, "smoke": bool(smoke)}
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    write_json(rec, paths["results_dir"] / "stage0.json")
    log("stage0 done; lock_sha256 %s" % rec["lock_sha256"][:16])
    return rec


def lock_problems(cfg, paths, allow=False):
    """Preflight list for analyze_*: stage0.json must exist and carry the same lock hash as the current config."""
    p = paths["results_dir"] / "stage0.json"
    if not p.exists():
        return [] if allow else ["stage0.json missing in %s (run stage0 first: windows / thresholds must be fixed before the representations are opened)" % p]
    rec = read_json(p)
    if rec.get("lock_sha256") != B.lock_sha256(cfg):
        return [] if allow else ["config sections %s changed after stage0 (lock %s != %s); rerun stage0 (a human decision) or pass --allow-config-change (recorded, pilot)" % (B.LOCK_KEYS, rec.get("lock_sha256", "")[:12], B.lock_sha256(cfg)[:12])]
    return []


# ------------------------------------------------------------------------------------------------ S1 computation
def _summary(ctx, pred, fps, sstv, la):
    s_eval = ctx.s_eval
    nfp = len(fps)
    e = {k: L.sse_ep(s_eval, pred[k]) for k in ("pm", "pmz", "pz")}
    r2 = {k: L.r2_from(e[k], sstv) for k in e}
    out = {"r2_M": r2["pm"], "r2_M_sz": r2["pmz"], "excess": r2["pmz"] - r2["pm"], "r2_sz_alone": r2["pz"], "alphas_by_fold": pred["alphas"], "by_role": {}, "by_level_mse_gain_over_var_s": {},
           "resid_corr_sz_vs_log_area_within_level": L.resid_corr(pred["pz"], la, ctx.lv_eval)}
    for ro in sorted(set(ctx.role_eval.tolist())):
        m = ctx.role_eval == ro
        a, b = L.r2_from(e["pm"], sstv, m), L.r2_from(e["pmz"], sstv, m)
        out["by_role"][ro] = {"r2_M": a, "r2_M_sz": b, "excess": b - a, "n_episodes": int(m.sum())}
    var_s = float(s_eval.var())
    for i, lv in enumerate(ctx.levels):
        m = ctx.lv_eval == i
        out["by_level_mse_gain_over_var_s"][lv] = float((e["pm"][m].sum() - e["pmz"][m].sum()) / (m.sum() * nfp) / var_s)
    return out, e


def excess_boot(e_pm, e_pmz, sstv, ix):
    return (e_pm[ix].sum(1) - e_pmz[ix].sum(1)) / sstv[ix].sum(1)


def s1_compute(ctx, cfg, reps, seeds, n_boot, n_perm, smoke=False, log_fn=None):
    """reps {name: (E,8,d)} with names enc_dino, enc_rand, pred_b_s<k>, pred_rand_s<k>, optional pixel16, actions. seeds: train seeds for which BOTH pred_b and pred_rand exist.
    Returns the s1 record (numbers only; verdict is made in aggregate)."""
    lg = log_fn or (lambda m: None)
    lam2 = float(cfg["readout"]["s1"]["stage2_ridge"])
    alphas = ctx.alphas(smoke)
    s1c = cfg["success"]["s1"]
    ci = float(s1c["ci"])
    ix = L.strat_boot_indices(ctx.lv_eval, n_boot, int(s1c["bootstrap"]["seed"]))
    rec = {"smoke": bool(smoke), "n_boot": n_boot, "n_perm": n_perm, "alphas_grid": alphas, "representations": sorted(reps), "seeds_present": sorted(seeds), "runs": {}, "windows": {}}
    store = {}
    for nm, rep in reps.items():
        for win in ("late", "early"):
            frames = cfg["windows"][win]
            fps = ctx.fps(frames)
            sstv = L.sst_ep(ctx.s_eval, len(fps))
            la = ctx.M5[ctx.eval_rows][:, fps, 0]
            rec["windows"][win] = list(frames)
            for pname in ("lolo", "group_cv", "train3"):
                if pname == "train3" and not cfg["protocols"]["train3"]["enabled"]:
                    continue
                t0 = time.time()
                pred = L.s1_run(rep, ctx.M5z, ctx.s, ctx.protos[pname], ctx.eval_rows, fps, alphas, lam2)
                summ, e = _summary(ctx, pred, fps, sstv, la)
                rec["runs"].setdefault(nm, {}).setdefault(win, {})[pname] = summ
                store[(nm, win, pname)] = (e["pm"], e["pmz"], sstv)
                lg("s1 %-14s %-5s %-8s excess %+.4f (M %.4f, M+sz %.4f) %.1fs" % (nm, win, pname, summ["excess"], summ["r2_M"], summ["r2_M_sz"], time.time() - t0))
    # ---- D_S1 per protocol (late window) with bootstrap CI
    def exc(nm, win, pname):
        pm, pmz, sstv = store[(nm, win, pname)]
        return (pm.sum() - pmz.sum()) / sstv.sum(), excess_boot(pm, pmz, sstv, ix)
    rec["D"] = {}
    for pname in ("lolo", "group_cv", "train3"):
        if any((("pred_b_s%d" % k, "late", pname) not in store) or (("pred_rand_s%d" % k, "late", pname) not in store) for k in seeds) or not seeds:
            continue
        per, bts = {}, []
        for k in sorted(seeds):
            eb, bb = exc("pred_b_s%d" % k, "late", pname)
            er, br = exc("pred_rand_s%d" % k, "late", pname)
            lo, hi = L.ci_of(bb - br, ci)
            per[str(k)] = {"excess_b": float(eb), "excess_rand": float(er), "D": float(eb - er), "ci_lo": lo, "ci_hi": hi}
            bts.append(bb - br)
        dm = float(np.mean([per[str(k)]["D"] for k in sorted(seeds)]))
        lo, hi = L.ci_of(np.mean(bts, 0), ci)
        rec["D"][pname] = {"per_seed": per, "D_mean_over_seeds": dm, "ci_lo": lo, "ci_hi": hi, "seeds": sorted(seeds), "bootstrap": "episodes redrawn within level (stratified), n=%d, no refit of readers" % n_boot,
                           "excess_b_mean": float(np.mean([per[str(k)]["excess_b"] for k in sorted(seeds)])), "excess_rand_mean": float(np.mean([per[str(k)]["excess_rand"] for k in sorted(seeds)]))}
    # ---- encoder level (descriptive) and report-only baselines (lolo, late)
    if ("enc_dino", "late", "lolo") in store and ("enc_rand", "late", "lolo") in store:
        ed, bd = exc("enc_dino", "late", "lolo")
        er, br = exc("enc_rand", "late", "lolo")
        lo, hi = L.ci_of(bd - br, ci)
        rec["D_encoder_level_descriptive"] = {"excess_dino": float(ed), "excess_rand_encoder": float(er), "D_enc": float(ed - er), "ci_lo": lo, "ci_hi": hi, "protocol": "lolo", "window": "late"}
    base = {}
    for nm in ("enc_rand", "pixel16", "actions"):
        if (nm, "late", "lolo") in store:
            base[nm] = float(exc(nm, "late", "lolo")[0])
    rs = [float(exc("pred_rand_s%d" % k, "late", "lolo")[0]) for k in seeds if ("pred_rand_s%d" % k, "late", "lolo") in store]
    if rs:
        base["pred_rand"] = float(np.mean(rs))
    eb_ = [float(exc("pred_b_s%d" % k, "early", "lolo")[0]) for k in seeds if ("pred_b_s%d" % k, "early", "lolo") in store]
    if eb_:
        base["early_window_b"] = float(np.mean(eb_))
    rec["baselines_excess_lolo_late"] = base
    rec["baselines_note"] = "excess = R2(s|M, s_z) - R2(s|M) of the baseline representation (same pipeline). early_window_b = mean over seeds of the (b) excess in the early window (negative control)."
    rec["actions_available"] = "actions" in reps
    rec["pixel16_available"] = "pixel16" in reps
    # ---- stratified permutation null (area-bin), lolo late
    rec["perm_null"] = None
    nulls_cfg = cfg["controls"]["perm_null"]
    if n_perm > 0 and seeds:
        names = [n for n in reps if any(n.startswith(p) for p in ("pred_b_s", "pred_rand_s")) or n in ("enc_dino", "enc_rand")]
        fps = ctx.fps(cfg["windows"]["late"])
        sstv = L.sst_ep(ctx.s_eval, len(fps))
        key = ctx.M5[ctx.eval_rows][:, fps, 0].mean(1)
        rng = np.random.RandomState(int(nulls_cfg["seed"]))
        nul = {n: np.zeros(n_perm) for n in names}
        for b in range(n_perm):
            sp, _ = L.stratified_perm_labels(ctx.s_eval, key, int(cfg["controls"]["area_bins"]), rng)
            sfull = ctx.s.copy()
            sfull[ctx.eval_rows] = sp
            for n in names:
                pr = L.s1_run(reps[n], ctx.M5z, sfull, ctx.protos["lolo"], ctx.eval_rows, fps, alphas, lam2)
                e0, e1 = L.sse_ep(sp, pr["pm"]), L.sse_ep(sp, pr["pmz"])
                sst_p = L.sst_ep(sp, len(fps))
                nul[n][b] = (e0.sum() - e1.sum()) / sst_p.sum()
            lg("s1 perm %d/%d" % (b + 1, n_perm))
        res = {}
        for n in names:
            obs = float(exc(n, "late", "lolo")[0])
            v = nul[n]
            res[n] = {"observed_excess": obs, "null_mean": float(v.mean()), "null_sd": float(v.std()), "null_q95": float(np.quantile(v, 0.95)), "null_max": float(v.max()),
                      "p_ge_observed": float((1 + (v >= obs).sum()) / (1 + len(v)))}
        dn = None
        if seeds and all(("pred_b_s%d" % k) in nul and ("pred_rand_s%d" % k) in nul for k in seeds):
            dn = np.mean([nul["pred_b_s%d" % k] - nul["pred_rand_s%d" % k] for k in seeds], 0)
            dobs = rec["D"]["lolo"]["D_mean_over_seeds"] if "lolo" in rec["D"] else None
            res["D_mean_over_seeds"] = {"observed": dobs, "null_mean": float(dn.mean()), "null_sd": float(dn.std()), "null_q95": float(np.quantile(dn, 0.95)),
                                        "p_ge_observed": (float((1 + (dn >= dobs).sum()) / (1 + len(dn))) if dobs is not None else None)}
        rec["perm_null"] = {"n": n_perm, "area_bins": int(cfg["controls"]["area_bins"]), "seed": int(nulls_cfg["seed"]), "protocol": "lolo", "window": "late", "by_representation": res,
                            "note": "labels s permuted among episodes inside the same quantile bin of the episode's window-mean log area; whole pipeline refit; same permutations for every representation"}
    arrs = {}
    for (nm, win, pname), (pm, pmz, sstv) in store.items():
        arrs["%s|%s|%s|sse_M" % (nm, win, pname)] = pm
        arrs["%s|%s|%s|sse_M_sz" % (nm, win, pname)] = pmz
    return rec, arrs


def load_reps(cfg, paths, with_seeds=True):
    """Pooled (E,8,d) float arrays for every available representation. Returns (reps, seeds_present, status)."""
    src = D.rep_sources(cfg, paths)
    shape = (int(cfg["data"]["n_train_rows"]) + int(cfg["data"]["n_test_rows"]), len(cfg["data"]["cached_frames"]))
    reps, status = {}, {}
    for nm, d in src.items():
        if not D.rep_available(d):
            status[nm] = "missing"
            continue
        reps[nm] = D.load_pooled(d, shape, log)
        status[nm] = "ok"
    seeds = [int(k) for k in cfg["representations"]["train_seeds"] if ("pred_b_s%d" % k) in reps and ("pred_rand_s%d" % k) in reps]
    meta = D.load_meta(paths, cfg)
    if cfg["controls"]["pixel_baseline"] and meta["pixel16"] is not None:
        reps["pixel16"] = meta["pixel16"]
        status["pixel16"] = "ok"
    else:
        status["pixel16"] = "missing"
    if cfg["controls"]["action_baseline"] and meta["actions"] is not None:
        reps["actions"] = meta["actions"]
        status["actions"] = "ok"
    else:
        status["actions"] = "missing (not in the cache; omitted)"
    return reps, seeds, status, meta


def analyze_s1(cfg, cfg2, paths, dry_run=False, smoke=False, allow_config_change=False):
    n_boot = int(cfg["smoke"]["bootstrap_n"]) if smoke else int(cfg["success"]["s1"]["bootstrap"]["n"])
    n_perm = int(cfg["smoke"]["perm_n"]) if smoke else int(cfg["controls"]["perm_null"]["n"])
    src = D.rep_sources(cfg, paths)
    log("analyze_s1 plan: protocols lolo (primary) / group_cv / train3, windows late %s + early %s, bootstrap %d, perm null %d, representations %s (available: %s)%s" % (
        cfg["windows"]["late"], cfg["windows"]["early"], n_boot, n_perm, sorted(src), sorted(n for n, d in src.items() if D.rep_available(d)), "  [SMOKE]" if smoke else ""))
    if dry_run:
        return None
    reps, seeds, status, meta = load_reps(cfg, paths)
    ctx = Ctx(cfg, cfg2, meta)
    if ctx.M5z is None:
        raise FileNotFoundError("mask_feat.npy missing: run export_meta first")
    for n in ("enc_dino", "enc_rand"):
        if n not in reps:
            raise FileNotFoundError("representation %s missing (%s)" % (n, src[n]["full"]))
    rec, arrs = s1_compute(ctx, cfg, reps, seeds, n_boot, n_perm, smoke, log_fn=log)
    rec.update({"stage": "analyze_s1", "representation_status": status, "lock_sha256": B.lock_sha256(cfg), "config_sha256": B.config_sha256(cfg), "created": time.strftime("%F %T"),
                "allow_config_change": bool(allow_config_change), "code_version": B.code_version()})
    if "actions" not in reps:
        rec["actions_note"] = "actions_raw.npy is not in the local caches (004/005); export_meta writes it from the 002 Q1 cache. Action-only baseline omitted."
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    write_json(rec, paths["results_dir"] / ("s1_smoke.json" if smoke else "s1.json"))
    np.savez_compressed(paths["results_dir"] / ("s1_sse_smoke.npz" if smoke else "s1_sse.npz"), **arrs)
    log("analyze_s1 done")
    return rec


# ------------------------------------------------------------------------------------------------ S2 computation
def s2_compute(ctx, cfg, reps, n_boot, smoke=False, log_fn=None):
    """reps: {enc_dino, enc_rand}. Window features end at windows.s2_end_frame."""
    lg = log_fn or (lambda m: None)
    alphas = ctx.alphas(smoke)
    r0 = int(cfg["readout"]["s2"]["window_dim"])
    s2c = cfg["success"]["s2"]
    ci = float(s2c["ci"])
    ix = L.strat_boot_indices(ctx.lv_eval, n_boot, int(s2c["bootstrap"]["seed"]))
    sst = L.sst_ep(ctx.s_eval, 1)
    end = int(cfg["windows"]["s2_end_frame"])
    late = list(cfg["windows"]["late"])
    Hs = [int(h) for h in cfg["windows"]["s2_H"]]
    feats = {"dino": reps["enc_dino"], "rand": reps["enc_rand"], "mask": L.mask_poly_frames(ctx.M5z)}
    nE = ctx.M5z.shape[0]
    rec = {"smoke": bool(smoke), "n_boot": n_boot, "reader_dim_r": r0, "windows": {"late": late, "end_frame": end, "H": Hs}, "runs": {}, "dims": {}}
    store = {}

    def run(fs, frames, pname, tag, r=r0, order=None):
        idx = ctx.fps(frames)
        W = L.window_rep(feats[fs], idx, order)
        pred, dims, alph = L.s2_run(W, ctx.s, ctx.protos[pname], ctx.eval_rows, r, alphas)
        e = L.sse_ep(ctx.s_eval, pred)
        store[(fs, tag, pname, r)] = e
        rec["runs"].setdefault(fs, {}).setdefault(pname, {})[tag + ("" if r == r0 else "|r%d" % r)] = {"r2": L.r2_from(e, sst), "frames": list(frames), "reader_input_dims": sorted(set(dims)), "alphas_by_fold": alph,
                                                                                                    "by_role": {ro: L.r2_from(e, sst, ctx.role_eval == ro) for ro in sorted(set(ctx.role_eval.tolist()))}}
        return e

    def hframes(H):
        return [f for f in late if f <= end][-H:]
    t0 = time.time()
    for pname in ("lolo", "group_cv"):
        for fs in ("dino", "rand", "mask"):
            for H in Hs:
                run(fs, hframes(H), pname, "H%d" % H)
        lg("s2 main %s done (%.0fs)" % (pname, time.time() - t0))
    # controls (lolo only)
    for fs in ("dino", "rand", "mask"):
        for H in [h for h in Hs if h > 1]:
            run(fs, [end] * H, "lolo", "repeat_H%d" % H)
    rng = np.random.RandomState(int(cfg["controls"]["shuffle_time"]["seed"]))
    for H in [h for h in Hs if h > 1]:
        order = np.stack([rng.permutation(H) for _ in range(nE)])
        for fs in ("dino", "rand", "mask"):
            run(fs, hframes(H), "lolo", "shuffle_H%d" % H, order=order)
    for w in cfg["windows"]["s2_frame0_windows"]:
        for fs in ("dino", "rand", "mask"):
            run(fs, list(w), "lolo", "frame0_" + "_".join(str(f) for f in w))
    for f in ctx.frames:
        for fs in ("dino", "mask"):
            run(fs, [f], "lolo", "single_frame_%d" % f)
    for r in [int(x) for x in cfg["readout"]["s2"]["window_dim_sensitivity"]]:
        for fs in ("dino", "mask"):
            for H in (min(Hs), max(Hs)):
                run(fs, hframes(H), "lolo", "H%d" % H, r=r)
    lg("s2 controls done (%.0fs)" % (time.time() - t0))

    def r2b(key):
        e = store[key]
        return L.boot_r2(e, sst, ix)
    Hlo, Hhi = min(Hs), max(Hs)

    def gain(fs, tag_hi, pname="lolo", r=r0, tag_lo=None):
        lo = store[(fs, tag_lo or "H%d" % Hlo, pname, r)]
        hi = store[(fs, tag_hi, pname, r)]
        pt = L.r2_from(hi, sst) - L.r2_from(lo, sst)
        bt = L.boot_r2(hi, sst, ix) - L.boot_r2(lo, sst, ix)
        return pt, bt

    def dstat(fs_num, tag_hi, pname="lolo", r=r0):
        g1, b1 = gain(fs_num, tag_hi, pname, r)
        g0, b0 = gain("mask", "H%d" % Hhi, pname, r)
        lo, hi = L.ci_of(b1 - b0, ci)
        return {"gain_numerator": float(g1), "gain_mask": float(g0), "D": float(g1 - g0), "ci_lo": lo, "ci_hi": hi}
    rec["D"] = {}
    for pname in ("lolo", "group_cv"):
        rec["D"][pname] = {"D_S2": dstat("dino", "H%d" % Hhi, pname), "gains": {fs: float(gain(fs, "H%d" % Hhi, pname)[0]) for fs in ("dino", "rand", "mask")},
                           "r2_by_H": {fs: {h: float(L.r2_from(store[(fs, "H%d" % h, pname, r0)], sst)) for h in Hs} for fs in ("dino", "rand", "mask")}}
    rec["baselines_D_analog_lolo"] = {"enc_rand": dstat("rand", "H%d" % Hhi), "repeat_dino": dstat("dino", "repeat_H%d" % Hhi)}
    rec["baselines_D_analog_lolo"]["note"] = "enc_rand: same quantity with the random-init encoder in place of DINO. repeat_dino: gain of the last frame repeated H times minus the H=1 value (no new information), minus the mask gain."
    rec["descriptive_controls_lolo"] = {"shuffle_time_D_analog": dstat("dino", "shuffle_H%d" % Hhi) if ("dino", "shuffle_H%d" % Hhi, "lolo", r0) in store else None,
                                        "shuffle_time_mask_gain": float(gain("mask", "shuffle_H%d" % Hhi)[0]), "repeat_mask_gain": float(gain("mask", "repeat_H%d" % Hhi)[0]),
                                        "repeat_dino_gain": float(gain("dino", "repeat_H%d" % Hhi)[0]), "shuffle_dino_gain": float(gain("dino", "shuffle_H%d" % Hhi)[0])}
    sens = {}
    for r in [int(x) for x in cfg["readout"]["s2"]["window_dim_sensitivity"]]:
        g1, b1 = gain("dino", "H%d" % Hhi, "lolo", r)
        g0, b0 = gain("mask", "H%d" % Hhi, "lolo", r)
        sens["r%d" % r] = {"D": float(g1 - g0), "gain_dino": float(g1), "gain_mask": float(g0)}
    rec["sensitivity_reader_dim_D"] = sens
    f0 = {}
    for w in cfg["windows"]["s2_frame0_windows"]:
        tag = "frame0_" + "_".join(str(f) for f in w)
        f0[tag] = {fs: float(L.r2_from(store[(fs, tag, "lolo", r0)], sst)) for fs in ("dino", "rand", "mask")}
    rec["frame0_positive_control_r2_lolo"] = f0
    arrs = {"%s|%s|%s|r%d|sse" % k: v for k, v in store.items()}
    return rec, arrs


def analyze_s2(cfg, cfg2, paths, dry_run=False, smoke=False, allow_config_change=False):
    n_boot = int(cfg["smoke"]["bootstrap_n"]) if smoke else int(cfg["success"]["s2"]["bootstrap"]["n"])
    log("analyze_s2 plan: H %s ending at frame %s, readers: PCA to <= %d columns + ridge, protocols lolo (primary) / group_cv, controls: mask history, repeat, time shuffle, random-init encoder, frame-0 windows, single frames; bootstrap %d%s" % (
        cfg["windows"]["s2_H"], cfg["windows"]["s2_end_frame"], cfg["readout"]["s2"]["window_dim"], n_boot, "  [SMOKE]" if smoke else ""))
    if dry_run:
        return None
    src = D.rep_sources(cfg, paths)
    meta = D.load_meta(paths, cfg)
    ctx = Ctx(cfg, cfg2, meta)
    if ctx.M5z is None:
        raise FileNotFoundError("mask_feat.npy missing: run export_meta first")
    shape = (ctx.n_train + ctx.n_test, len(ctx.frames))
    reps = {}
    for n in ("enc_dino", "enc_rand"):
        if not D.rep_available(src[n]):
            raise FileNotFoundError("representation %s missing (%s)" % (n, src[n]["full"]))
        reps[n] = D.load_pooled(src[n], shape, log)
    rec, arrs = s2_compute(ctx, cfg, reps, n_boot, smoke, log_fn=log)
    rec.update({"stage": "analyze_s2", "lock_sha256": B.lock_sha256(cfg), "config_sha256": B.config_sha256(cfg), "created": time.strftime("%F %T"), "allow_config_change": bool(allow_config_change), "code_version": B.code_version()})
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    write_json(rec, paths["results_dir"] / ("s2_smoke.json" if smoke else "s2.json"))
    np.savez_compressed(paths["results_dir"] / ("s2_sse_smoke.npz" if smoke else "s2_sse.npz"), **arrs)
    log("analyze_s2 done")
    return rec


# ------------------------------------------------------------------------------------------------ aggregate
def pilot_reasons(cfg, results_dir, recs, stage0_ok, extra=()):
    r = []
    if cfg["pilot"]:
        r.append("config.yaml pilot flag is true")
    if Path(results_dir).resolve() != B.default_results_dir().resolve():
        r.append("results dir %s is not the experiment results dir (pilot / separate run)" % Path(results_dir).resolve())
    for nm, rec in recs.items():
        if rec is None:
            continue
        if rec.get("smoke"):
            r.append("%s was produced with --smoke (reduced bootstrap / perm / alpha grid)" % nm)
        if rec.get("allow_config_change"):
            r.append("%s was produced with --allow-config-change" % nm)
    if not stage0_ok:
        r.append("stage0 missing or its lock hash differs from the current config")
    r += list(extra)
    return r


def aggregate(cfg, cfg2, paths, dry_run=False, smoke=False, extra_reasons=()):
    log("aggregate: verdicts S1 / S2 (criteria read from config) -> results.json")
    if dry_run:
        return None
    rd = paths["results_dir"]
    sfx = "_smoke" if smoke else ""
    s0 = read_json(rd / "stage0.json") if (rd / "stage0.json").exists() else None
    s1 = read_json(rd / ("s1%s.json" % sfx)) if (rd / ("s1%s.json" % sfx)).exists() else None
    s2 = read_json(rd / ("s2%s.json" % sfx)) if (rd / ("s2%s.json" % sfx)).exists() else None
    lock = B.lock_sha256(cfg)
    stage0_ok = s0 is not None and s0.get("lock_sha256") == lock
    sc1, sc2 = cfg["success"]["s1"], cfg["success"]["s2"]
    req = [int(x) for x in cfg["representations"]["train_seeds"]]
    # ---- S1
    if s1 is None or "lolo" not in s1.get("D", {}):
        v1 = {"status": L.NOT_EVAL, "reason": "s1.json missing or has no lolo D block (seeds present: %s)" % (s1.get("seeds_present") if s1 else None), "detection_wording_allowed": False, "threshold": sc1["threshold"],
              "reading": "not_evaluable: S1 판정 불가."}
        if s1 and s1.get("runs"):
            v1["exploratory_note"] = "see s1.json"
    else:
        d = s1["D"]["lolo"]
        per = {int(k): v["D"] for k, v in d["per_seed"].items()}
        per_full = {k: per.get(k) for k in req}
        v1 = L.judge_s1(per_full, d["D_mean_over_seeds"], d["ci_lo"], d["ci_hi"], float(sc1["threshold"]), req, s1.get("baselines_excess_lolo_late", {}), float(sc1["ci_lower_gt"]), float(sc1["all_seeds_gt"]))
        v1["exploratory_per_seed_available"] = {str(k): v["D"] for k, v in d["per_seed"].items()}
        v1["judged"] = "primary protocol lolo (leave-one-level-out over the 9 test levels), late window frames %s, D_S1 = mean over train seeds of [excess R2 (b)] - [excess R2 random-init predictor]" % cfg["windows"]["late"]
        if len(d["per_seed"]) < len(req):
            v1["status"] = L.NOT_EVAL
            v1["reason"] = "only train seed(s) %s are present; S1 needs %s (user-confirmed: all of seeds 0/1/2). Values are exploratory." % (sorted(per), req)
            v1["reading"] = "not_evaluable: seed %s 만 있어 S1 은 판정하지 않고 탐색값만 보고한다." % sorted(per)
            v1["detection_wording_allowed"] = False
    # ---- S2
    if s2 is None or "lolo" not in s2.get("D", {}):
        v2 = {"status": L.NOT_EVAL, "reason": "s2.json missing", "detection_wording_allowed": False, "threshold": sc2["threshold"], "reading": "not_evaluable: S2 판정 불가."}
    else:
        d = s2["D"]["lolo"]["D_S2"]
        bl = {k: (v["D"] if isinstance(v, dict) else None) for k, v in s2["baselines_D_analog_lolo"].items() if k != "note"}
        v2 = L.judge_s2(d["D"], d["ci_lo"], d["ci_hi"], float(sc2["threshold"]), bl, float(sc2["ci_lower_gt"]))
        v2["judged"] = "primary protocol lolo, window ends at frame %s, D_S2 = [R2(H=4) - R2(H=1)]_DINO - [same]_mask history" % cfg["windows"]["s2_end_frame"]
    reasons = pilot_reasons(cfg, rd, {"s1": s1, "s2": s2}, stage0_ok, extra_reasons)
    if smoke:
        reasons.append("aggregate ran on --smoke inputs")
    cv = B.code_version()
    from exp002.common import env_info
    res = {"experiment": cfg["name"], "pilot": bool(reasons), "pilot_reasons": reasons, "pilot_config_flag": bool(cfg["pilot"]),
           "git_status_dirty": cv["git_status_dirty"], "code_version": cv, "config_sha256": B.config_sha256(cfg), "lock_sha256": lock,
           "release_checklist": {"pilot_is_false": not bool(reasons), "git_status_dirty_is_false": cv["git_status_dirty"] is False,
                                 "note": "main run results should have both true (hypotheses.md 016 common rule)"},
           "stage0": {"present": s0 is not None, "lock_matches_current_config": stage0_ok, "created": (s0 or {}).get("created")},
           "inputs": {"s1_json": s1 is not None, "s2_json": s2 is not None, "s1_representation_status": (s1 or {}).get("representation_status"), "s1_seeds_present": (s1 or {}).get("seeds_present"),
                      "actions_available": (s1 or {}).get("actions_available"), "pixel16_available": (s1 or {}).get("pixel16_available")},
           "success": {"s1": dict(sc1), "s2": dict(sc2)},
           "s1": {"verdict": v1, "D": (s1 or {}).get("D"), "baselines_excess_lolo_late": (s1 or {}).get("baselines_excess_lolo_late"), "D_encoder_level_descriptive": (s1 or {}).get("D_encoder_level_descriptive"),
                  "perm_null": (s1 or {}).get("perm_null")},
           "s2": {"verdict": v2, "D": (s2 or {}).get("D"), "baselines_D_analog_lolo": (s2 or {}).get("baselines_D_analog_lolo"), "frame0_positive_control_r2_lolo": (s2 or {}).get("frame0_positive_control_r2_lolo"),
                  "descriptive_controls_lolo": (s2 or {}).get("descriptive_controls_lolo")},
           "environment": env_info(), "interpretation": None}
    write_json(res, rd / ("results%s.json" % sfx))
    if Path(rd).resolve() == B.default_results_dir().resolve() and not smoke:
        write_json(res, paths["exp"] / "results.json")
    log("aggregate done (pilot=%s): S1 %s, S2 %s" % (res["pilot"], v1["status"], v2["status"]))
    return res


# ------------------------------------------------------------------------------------------------ check
def check(cfg, cfg2, paths):
    bad = 0
    print("cache dirs: 004 %s | 005 %s | 016 %s" % (paths["cache004"], paths["cache005"], paths["cache016"]))
    for n, ok, d in B.consistency_checks(cfg, cfg2):
        print("  [%s] %s %s" % ("ok" if ok else "FAIL", n, "" if ok else d))
        bad += (not ok)
    src = D.rep_sources(cfg, paths)
    E, nF = int(cfg["data"]["n_train_rows"]) + int(cfg["data"]["n_test_rows"]), len(cfg["data"]["cached_frames"])
    for n, d in sorted(src.items()):
        full, pooled = d["full"], d["pooled"]
        if full.exists():
            a = np.load(full, mmap_mode="r")
            ok = tuple(a.shape) == (E, nF, 196, 384) and a.dtype == np.float16
            smp = np.asarray(a[::300], np.float32)
            fin = bool(np.isfinite(smp).all())
            print("  [%s] %-14s full %s shape %s dtype %s finite(sample)=%s%s" % ("ok" if ok and fin else "FAIL", n, full, a.shape, a.dtype, fin, "  pooled=%s" % pooled.exists()))
            bad += not (ok and fin)
        elif pooled.exists():
            a = np.load(pooled, mmap_mode="r")
            ok = tuple(a.shape) == (E, nF, 384)
            print("  [%s] %-14s pooled only %s shape %s" % ("ok" if ok else "FAIL", n, pooled, a.shape))
            bad += not ok
        else:
            print("  [--] %-14s MISSING (%s)%s" % (n, full, "  -> S1 needs all train seeds; run `extract` (GPU) for seeds 1,2" if "_s" in n and not n.endswith("_s0") else ""))
            if n in ("enc_dino", "enc_rand") or n.endswith("_s0"):
                bad += 1
    meta = D.load_meta(paths, cfg)
    for k in ("mask_raw", "actions", "pixel16"):
        print("  [%s] meta %-9s %s" % ("ok" if meta[k] is not None else "--", k, "" if meta[k] is not None else "missing (export_meta writes it from the 002 Q1 cache on Colab)"))
    if meta["mask_raw"] is None:
        bad += 1
    # row layout vs 010 tasks (row, lvl, s_eval) and mask_feat vs area_eval
    ip = paths["inputs010"]
    if ip.exists():
        z = np.load(ip)
        levels = list(cfg2["data"]["levels"])
        rows = D.build_rows(cfg, cfg2)
        lv, s, _, part = D.row_arrays(rows, levels)
        ok = bool((lv[z["row"]] == z["lvl"]).all() and np.allclose(s[z["row"]], z["s_eval"]) and (part[z["row"]] == "test").all())
        print("  [%s] derived row table agrees with 010 tasks (row -> level index, s_eval) for %d inputs" % ("ok" if ok else "FAIL", len(z["row"])))
        bad += not ok
        if meta["mask_raw"] is not None:
            pos = {f: i for i, f in enumerate(cfg["data"]["cached_frames"])}
            m = meta["mask_raw"][z["row"], [pos[int(f)] for f in z["frame"]]]
            ok = bool(np.allclose(m, z["area_eval"], atol=1e-3))
            print("  [%s] meta mask_feat equals 010 area_eval at the 900 eval inputs" % ("ok" if ok else "FAIL"))
            bad += not ok
    else:
        print("  [--] 010 tasks file missing (%s)" % ip)
    if meta["rows"] is not None:
        rows = D.build_rows(cfg, cfg2)
        ok = len(meta["rows"]) == len(rows) and all(a["level"] == b["level"] and a["part"] == b["part"] and a["rank_in_level"] == b["rank_in_level"] for a, b in zip(meta["rows"], rows))
        print("  [%s] meta rows.json (002 Q1 cache rows) equals the row table derived from the config" % ("ok" if ok else "FAIL"))
        bad += not ok
    s0 = paths["results_dir"] / "stage0.json"
    print("  stage0.json present: %s%s" % (s0.exists(), ("  lock matches config: %s" % (read_json(s0).get("lock_sha256") == B.lock_sha256(cfg))) if s0.exists() else ""))
    seeds = [k for k in cfg["representations"]["train_seeds"] if D.rep_available(src["pred_b_s%d" % k]) and D.rep_available(src["pred_rand_s%d" % k])]
    print("train seeds with both (b) and random-init pred_out6: %s of %s%s" % (seeds, list(cfg["representations"]["train_seeds"]), "" if len(seeds) == 3 else "  -> S1 verdict would be not_evaluable (exploratory only)"))
    print("check: %s" % ("OK" if not bad else "%d problem(s)" % bad))
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------------ export_meta (Colab, CPU)
def export_meta(cfg, cfg2, paths, dry_run=False):
    from exp002 import common as C2
    p2 = C2.resolve_paths(cfg2)
    md = D.meta_dir(paths)
    log("export_meta plan: 002 Q1 cache %s -> %s {mask_feat.npy, actions_raw.npy, pixel16.npy (%dx%d blocks), rows.json, meta.json}" % (p2["cache"] / "q1_tokens", md, cfg["representations"]["pixel16_grid"], cfg["representations"]["pixel16_grid"]))
    if dry_run:
        return None
    from exp002 import cache as CA
    C = CA.load(p2, "")
    rows = D.build_rows(cfg, cfg2)
    q = C["rows"]
    ok = len(q) == len(rows) and all(a["level"] == b["level"] and a["part"] == b["part"] and a["rank_in_level"] == b["rank_in_level"] and abs(a["nominal_log_area"] - b["nominal_log_area"]) < 1e-9 for a, b in zip(q, rows))
    if not ok:
        raise RuntimeError("002 Q1 cache rows do not match the row table derived from the config (layout assumption of 016 broken)")
    arrs = D.export_meta_arrays(C, cfg, int(cfg["representations"]["pixel16_grid"]), log)
    md.mkdir(parents=True, exist_ok=True)
    sha = {}
    for k, a in arrs.items():
        np.save(md / (k + ".npy"), a)
        sha[k + ".npy"] = hashlib.sha256((md / (k + ".npy")).read_bytes()).hexdigest()
    write_json([{k: r[k] for k in ("id", "part", "level", "role", "rank_in_level", "nominal_log_area", "split", "name") if k in r} for r in q], md / "rows.json")
    write_json({"source": str(p2["cache"] / "q1_tokens"), "q1_meta": C["meta"], "shapes": {k: list(a.shape) for k, a in arrs.items()}, "sha256": sha, "cached_frames_pixel16": cfg["data"]["cached_frames"],
                "mask_feat_frames": 13, "actions_shape_note": "(E,60,6) raw actions", "created": time.strftime("%F %T")}, md / "meta.json")
    log("export_meta done: %s" % {k: tuple(a.shape) for k, a in arrs.items()})
    return arrs


# ------------------------------------------------------------------------------------------------ extract (GPU)
def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def extract_done(paths, seed):
    return paths["cache016"] / ("extract_s%d.json" % seed)


def extract(cfg, cfg2, paths, seeds=None, dry_run=False, fresh=False):
    from exp002 import common as C2
    p2 = C2.resolve_paths(cfg2)
    seeds = [int(s) for s in (seeds if seeds is not None else cfg["extract"]["train_seeds"])]
    cond = cfg["base"]["condition"]
    todo = [s for s in seeds if fresh or not extract_done(paths, s).exists()]
    log("extract plan: condition %s, train seeds %s (todo %s), layer %s, output %s, random-init predictor seed = %d + train seed; per checkpoint: real + random-init predictor over %d episodes x %d frames "
        "(005 feat measured ~137 s/checkpoint on a Colab L4 (log 2026-11-09), 추정 here: ~5 min for 2 checkpoints plus model load)" % (
            cond, seeds, todo, cfg["extract"]["layer"]["name"], paths["cache016"], cfg["representations"]["random_init_seed_base"], cfg["data"]["n_train_rows"] + cfg["data"]["n_test_rows"], len(cfg["data"]["cached_frames"])))
    for s in seeds:
        rdir = C2.run_dir(p2, C2.run_name(cond, s))
        log("  seed %d checkpoint dir %s exists=%s DONE=%s" % (s, rdir, rdir.exists(), (rdir / "DONE").exists()))
    if dry_run:
        return None
    import torch
    from exp002 import cache as CA, evalgrid as EG, model_io as M
    from exp004 import deep as DP
    from exp005 import feats as FE
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        log("WARNING: no CUDA device; extraction on CPU is very slow")
    C = CA.load(p2, "")
    W = EG.windows(cfg2)
    frames = list(W["union"])
    if frames != list(cfg["data"]["cached_frames"]):
        raise RuntimeError("002 frame union %s != config data.cached_frames %s" % (frames, cfg["data"]["cached_frames"]))
    layer = dict(cfg["extract"]["layer"])
    outs = []
    for seed in todo:
        t0 = time.time()
        rdir = C2.run_dir(p2, C2.run_name(cond, seed))
        if not (rdir / "DONE").exists():
            raise FileNotFoundError("002 run %s has no DONE" % rdir)
        model, tcfg, ep = M.load_world_model(p2["acwm_src"], rdir, dev)
        fp = M.encoder_fingerprint(model.encoder)
        if fp != C["meta"]["encoder_fingerprint"]:
            raise RuntimeError("encoder of %s differs from the Q1 cache encoder" % rdir)
        H = int(tcfg.num_hist)
        nb = M.n_blocks(model)
        if layer["depth"] > nb:
            raise ValueError("layer %s deeper than the model's %d blocks" % (layer["name"], nb))
        mean, std, _ = M.action_stats_for_run(cfg2, rdir, tcfg)
        # sanity: encoder visual part vs cached tokens_dino (first batch)
        ids = list(range(int(cfg["extract"]["batch_episodes"])))
        x = M.frames_to_float(np.asarray(C["frames_u8"][ids])).to(dev)
        acts = M.acts_from_raw(torch.as_tensor(np.asarray(C["actions_raw"][ids])), mean, std).to(dev)
        with torch.no_grad():
            z_all = M.encode_batch(model, x, acts)
        dif = float((z_all[..., :M.D_VIS].float().cpu() - torch.as_tensor(np.asarray(C["tokens_dino"][ids], np.float32))).abs().max())
        log("seed %d: first batch max |encode_batch visual - cached tokens_dino| = %.3g (cache is fp16); num_hist %d; predictor blocks %d" % (seed, dif, H, nb))
        models = {"real": model, "rand": DP.random_init_predictor(model, int(cfg["representations"]["random_init_seed_base"]) + seed)}
        paths["cache016"].mkdir(parents=True, exist_ok=True)
        wr = FE.extract_layers(models, C, H, frames, [layer], paths["cache016"], mean, std, dev, int(cfg["extract"]["batch_episodes"]), "_s%d" % seed, label="extract s%d" % seed)
        pooled = {}
        for p in wr:
            nm = "pred_rand_s%d" % seed if "_rand_" in p.name else "pred_b_s%d" % seed
            a = D.pool_full(p, D.pooled_dir(paths) / (nm + ".npy"), (C["tokens_dino"].shape[0], len(frames)), log)
            pooled[nm] = {"shape": list(a.shape), "finite": bool(np.isfinite(a).all())}
        meta = {"seed": seed, "condition": cond, "run": rdir.name, "epoch": ep, "checkpoint_sha256": sha256_file(rdir / "checkpoints" / "model_latest.pth"), "num_hist": H, "n_predictor_blocks": nb,
                "layer": layer, "random_init_seed": int(cfg["representations"]["random_init_seed_base"]) + seed, "encoder_fingerprint": fp, "first_batch_max_abs_diff_encoder_vs_cache": dif,
                "files": [str(p) for p in wr], "pooled": pooled, "seconds": round(time.time() - t0, 1), "finished": time.strftime("%F %T"), "device": str(dev), "frames": frames}
        write_json(meta, extract_done(paths, seed))
        if not cfg["extract"]["keep_full_features"]:
            for p in wr:
                p.unlink()
        outs.append(meta)
        log("extract seed %d done in %.0fs" % (seed, time.time() - t0))
        del model, models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outs
