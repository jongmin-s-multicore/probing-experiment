"""GPU stage of 021 for ONE checkpoint. Reuses 020 (Context, rollout_errors, build_cal_set, ReadoutSet) and re-creates the 020 C3 items, donors and rng path so that arm `full` reproduces 020's C3 token sets.
For every calibration item (a248 'erase' items and a026 'fill' items x episodes x ks; the C3 token set does not depend on the item kind but the rng path does) the real tokens plus each arm's error perturbation are read by RD, RP_all9, RP_ind, RK;
per-item areas and the per-patch scores of the patch readouts (float16) are stored. Nothing else (no token arrays)."""
from __future__ import annotations

import time

import numpy as np

from . import base as B
from .base import log, K_FRAMES, HORIZON, P_TOK, D_VIS
from . import arms as AR
from exp020 import calib as CB, extract as EX20


def plan_items(ctx, cfg, smoke):
    """Same item list and order as 020 extract.calibration (erase level first, then fill level; episodes in eval order with rank_in_level < n_cal; ks inner)."""
    cc = cfg["calibration"]
    rows = ctx.rows
    n_cal = int(cfg["smoke"]["n_cal_episodes"] if smoke else cc["n_cal_episodes"])
    ks = cfg["smoke"]["ks"] if smoke else cc["ks"]
    items = []
    for lv, kind in ((cc["erase_level"], "erase"), (cc["fill_level"], "fill")):
        eps = [i for i in ctx.eval_idx if rows[i]["level"] == lv and rows[i]["rank_in_level"] < n_cal]
        for i in eps:
            for k in ks:
                items.append({"ep": int(i), "level": lv, "k": int(k), "kind": kind, "fold": int(ctx.fold[i])})
    return items


def make_cands(ctx, cfg):
    """Donor candidate function with its OWN RandomState(calibration.seed), consumed in item order exactly like the closure in 020 extract.calibration (rng.choice only when the pool exceeds max_donors)."""
    cc = cfg["calibration"]
    rows = ctx.rows
    rng = np.random.RandomState(int(cc["seed"]))
    test_rows = [i for i, r in enumerate(rows) if r["part"] == "test"]

    def cands(it):
        pool = [j for j in test_rows if ctx.fold[j] == it["fold"] and j != it["ep"]]
        if it["kind"] == "fill":
            pool = [j for j in pool if ctx.ratio[rows[j]["level"]] >= cc["fill_donor_min_ratio"]]
        if len(pool) > int(cc["max_donors"]):
            pool = list(rng.choice(pool, int(cc["max_donors"]), replace=False))
        return pool
    return cands


def ind_error_rows(ctx, cfg, smoke):
    n_err = int(cfg["smoke"]["n_err_episodes"] if smoke else cfg["calibration"]["n_err_episodes"])
    rows = [i for i, r in enumerate(ctx.rows) if r["part"] == "test" and r["level"] == "ind" and r["rank_in_level"] < n_err]
    assert len(rows) > 0, "no ind test rows for the C3 error source"
    return rows


def own_pool_rows(ctx, cfg, smoke, level):
    n = int(cfg["smoke"]["own_pool_n"] if smoke else cfg["arms"]["own_pool_n"])
    return [i for i, r in enumerate(ctx.rows) if r["part"] == "test" and r["level"] == level and r["rank_in_level"] < n]


def choose_own(items, pools, seed):
    """own arm: for every item (in order) a uniformly random error episode of the SAME level as the item, different from the item's own episode. -> list of (pool position, cache row)."""
    rng = np.random.RandomState(int(seed))
    out = []
    for it in items:
        pool = [j for j in pools[it["level"]] if j != it["ep"]]
        assert pool, "own pool of level %s is empty after removing the item episode" % it["level"]
        j = pool[int(rng.randint(0, len(pool)))]
        out.append((pools[it["level"]].index(j), j))
    return out


def run_arms(items, cs, err, ind_rows, err_own, own_choice, ctx, cfg, ro, dev, read_batch=48):
    """Core of the stage on arrays (testable on CPU with toy readouts). Returns the arrays dict.
    items: list; cs: output of build_cal_set (z_base (n,196,D), z_c3, err_ep); err (n_err,12,196,D) ind errors; err_own {level: (n_pool,12,196,D)}; own_choice from choose_own."""
    import torch
    n = len(items)
    arms = B.all_arms(cfg)
    scales = list(cfg["arms"]["scales"])
    dist = int(cfg["split"]["chessboard_dist"])
    rp, rg = np.random.RandomState(int(cfg["arms"]["perm_seed"])), np.random.RandomState(int(cfg["arms"]["gauss_seed"]))
    names = ro.names()
    out = {}
    for arm in ["base"] + arms:
        for r in names:
            out["area__%s__%s" % (r, arm)] = np.full(n, np.nan)
            if r != "rd":
                out["score__%s__%s" % (r, arm)] = np.zeros((n, P_TOK), np.float16)
    for arm in arms:
        out["dnorm_sum__%s" % arm] = np.zeros(n)
    mB, mC = np.zeros((n, P_TOK), bool), np.zeros((n, P_TOK), bool)
    en = np.zeros((n, P_TOK), np.float16)
    shares = {}
    for a in range(0, n, read_batch):
        b = min(n, a + read_batch)
        sets = {arm: [] for arm in ["base"] + arms}
        for i in range(a, b):
            it = items[i]
            k = it["k"]
            tok = cs["z_base"][i]
            j = int(cs["err_ep"][i])
            e = err[j, k - 1]
            assert np.array_equal(cs["z_c3"][i], tok + e), "z_c3 differs from tok + err[err_ep, k-1] (item %d): the 020 C3 construction is not reproduced" % i
            Bm, Cm = AR.split_masks(ctx.cov[ind_rows[j]], k, dist)
            assert np.all(Bm ^ Cm)
            lv_pool, _ = own_choice[i]
            e_own = err_own[it["level"]][lv_pool, k - 1]
            d = AR.make_deltas(e, Bm, Cm, e_own, rp, rg, scales)
            mB[i], mC[i] = Bm, Cm
            en[i] = np.linalg.norm(e, axis=-1).astype(np.float16)
            for key, v in AR.norm_shares(e, Bm, Cm).items():
                shares.setdefault(key, np.full(n, np.nan))[i] = np.nan if v is None else v
            sets["base"].append(tok)
            for arm in arms:
                out["dnorm_sum__%s" % arm][i] = float(np.linalg.norm(d[arm].astype(np.float64), axis=-1).sum())
                sets[arm].append(tok + d[arm])
        sf = torch.as_tensor([1 - items[i]["fold"] for i in range(a, b)], dtype=torch.long, device=dev)
        for arm, lst in sets.items():
            z = torch.as_tensor(np.stack(lst), dtype=torch.float32, device=dev)
            rr = ro.read_all(z, sf, with_score=True)
            for r, v in rr.items():
                out["area__%s__%s" % (r, arm)][a:b] = v["area"]
                if v["score"] is not None:
                    out["score__%s__%s" % (r, arm)][a:b] = v["score"].astype(np.float16)
    out["mask_B"], out["mask_C"], out["err_norm"] = mB, mC, en
    for key, v in shares.items():
        out["share__" + key] = v
    return out


def extract_model(model, ctx, st, ro, cfg, dev, smoke, tag=""):
    """-> (arrays, meta). Order: ind error rollouts (020 rollout_errors, same batch size), 020 C3 item/donor/rng reconstruction (build_cal_set), own-error rollouts, arms."""
    import torch
    with torch.no_grad():
        tm = EX20.Timer()
        bs = int(cfg["extract"]["batch_episodes"])
        cc = cfg["calibration"]
        theta = cfg["regions"]["cov_threshold"]
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ind_rows = ind_error_rows(ctx, cfg, smoke)
        tm.tic("err_ind", dev)
        err = EX20.rollout_errors(model, ctx, np.array(ind_rows), st, dev, cfg, bs)
        tm.toc("err_ind", dev)
        items = plan_items(ctx, cfg, smoke)
        assert items, "no items (calibration episodes missing in the evaluated set)"
        cands = make_cands(ctx, cfg)
        ratio_of = lambda it: ctx.ratio[it["level"]]
        tm.tic("build_cal_set", dev)
        cs = CB.build_cal_set(items, lambda e, k: np.asarray(ctx.tokens[e, k], np.float32), lambda e, k: np.asarray(ctx.cov[e, k], np.float32), cands, ratio_of, err, theta,
                              cc["fill_donor_cov_min"], int(cc["seed"]))
        tm.toc("build_cal_set", dev)
        pools = {lv: own_pool_rows(ctx, cfg, smoke, lv) for lv in (cc["erase_level"], cc["fill_level"])}
        tm.tic("err_own", dev)
        err_own = {lv: EX20.rollout_errors(model, ctx, np.array(p), st, dev, cfg, bs) for lv, p in pools.items()}
        tm.toc("err_own", dev)
        own_choice = choose_own(items, pools, cfg["arms"]["own_seed"])
        tm.tic("arms", dev)
        out = run_arms(items, cs, err, ind_rows, err_own, own_choice, ctx, cfg, ro, dev, int(cfg["extract"]["item_batch"]))
        tm.toc("arms", dev)
    out.update({"cal__ep": np.array([it["ep"] for it in items]), "cal__level": np.array([it["level"] for it in items]), "cal__kind": np.array([it["kind"] for it in items]),
                "cal__k": np.array([it["k"] for it in items]), "cal__err_ep": cs["err_ep"], "cal__err_row": np.array([ind_rows[int(j)] for j in cs["err_ep"]]),
                "cal__own_row": np.array([c[1] for c in own_choice]), "eval_idx": np.array(sorted(set(it["ep"] for it in items)))})
    meta = {"n_items": len(items), "n_err_episodes": len(ind_rows), "own_pool_sizes": {k: len(v) for k, v in pools.items()}, "arms": ["base"] + B.all_arms(cfg), "readouts": ro.names(),
            "timers": tm.t, "seconds_total_extract_model": time.time() - t0, "error_mode": cc["error_mode"], "smoke": bool(smoke)}
    if dev.type == "cuda":
        meta["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return out, meta
