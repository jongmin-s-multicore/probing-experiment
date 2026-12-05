"""CPU selftest with synthetic data / toy models (nothing here is a result). python run.py selftest
Known-answer tests for every metric, the region partition, the signed change, the calibration (C1/C2/C3 pass for an ideal readout and FAIL for deliberately broken ones),
the bootstrap clustering, the source/evaluation split, the verdict branches (incl. not_evaluable and pilot gating), the extraction loop on a toy world model and the mini-cache builder."""
from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
import traceback
from pathlib import Path

import numpy as np

from . import base as B
from .base import log

PASS, FAIL, SKIP = [], [], []


def check(name, fn):
    try:
        r = fn()
        if r == "skip":
            SKIP.append(name)
            log("SKIP %s" % name)
        else:
            PASS.append(name)
            log("ok   %s" % name)
    except Exception as e:
        FAIL.append((name, repr(e)))
        log("FAIL %s: %r" % (name, e))
        traceback.print_exc()


LEVELS = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
RATIO = {"a026": 0.259, "a040": 0.399, "a060": 0.599, "a080": 0.801, "ind": 1.0, "a125": 1.249, "a160": 1.6, "a200": 2.0, "a248": 2.479}
SIDE = {"a026": 3, "a040": 4, "a060": 5, "a080": 5, "ind": 6, "a125": 7, "a160": 8, "a200": 8, "a248": 9}


def block_cov(side, r0=None):
    c = np.zeros((14, 14), np.float32)
    s = (14 - side) // 2 if r0 is None else r0
    c[s:s + side, s:s + side] = 1.0
    return c.reshape(-1)


# ================================================================================================ synthetic analysis world
def synth_world(cfg, cfg2, per_level=6, seed=0, drop_levels=()):
    from . import analyze as AN
    rng = np.random.RandomState(seed)
    rows, cov, real = [], [], []
    for l in [x for x in LEVELS if x not in drop_levels]:
        for r in range(per_level):
            rows.append({"level": l, "rank_in_level": r, "part": "test"})
            c = block_cov(SIDE[l])
            cov.append(np.repeat(c[None], 13, 0))
            real.append(np.full(13, 256.0 * SIDE[l] ** 2) * (1 + 0.02 * rng.randn()))
    cov, real = np.stack(cov), np.stack(real)
    fold = np.array([r["rank_in_level"] % 2 for r in rows])
    c2 = copy.deepcopy(cfg)
    c2["eval_episodes_per_level"] = per_level
    info = AN.build_info(c2, cfg2, rows, real, cov, fold, {"rp_all9": [0.1, 0.1], "rp_ind": [0.1], "rk": [0.5]})
    return c2, info


def synth_arrays(cfg, info, gamma12=0.5, b_effect=True, break_readouts=(), seed=0, ex_fn=None):
    """Arrays of one model: pred area A_k = real^(1-g_k) * ind^g_k with g_k rising linearly 0 -> gamma12 (slope 1-g_k); scores; ideal calibration (readouts in break_readouts get C2 broken)."""
    rng = np.random.RandomState(seed)
    E = len(info["lidx"])
    ra = info["real_area"]
    m_ind = info["lidx"] == info["levels"].index("ind")
    ind = np.exp(np.log(ra[m_ind][:, 1:13]).mean(0)) if m_ind.any() else np.full(12, np.nan)
    g = np.linspace(0, gamma12, 12)
    pred = np.exp((1 - g) * np.log(ra[:, 1:13]) + g * np.log(ind))
    a = {}
    ex = np.zeros((E, 12, 196), np.float32)
    big = np.isin(info["lidx"], [info["levels"].index(x) for x in ("a200", "a248")])
    small = np.isin(info["lidx"], [info["levels"].index(x) for x in ("a026", "a040")])
    if b_effect:
        ex = np.where((info["labels"] == 1) & big[:, None, None], -0.5, ex)
        ex = np.where((info["labels"] == 2) & small[:, None, None], 0.5, ex)
    if ex_fn is not None:
        ex = ex_fn(info).astype(np.float32)
    n = 4
    levs = np.array(["a248"] * n + ["a026"] * n)
    ks = np.array([1, 4, 8, 12] * 2)
    dA = np.array([-256.0 * 20] * n + [256.0 * 12] * n)
    for r in ("rd", "rp_all9", "rp_ind", "rk"):
        a["area__%s__real" % r] = ra.copy()
        for m in ("ol_feedback", "ol_reset", "tf1", "noise"):
            a["area__%s__%s" % (r, m)] = pred.copy() if not (r == "rd" and m == "noise") else np.full((E, 12), np.nan)
        A0 = np.full(2 * n, 256.0 * 50)
        a["cal__A0__" + r] = A0
        a["cal__A_c2__" + r] = A0 + (dA if r not in break_readouts else 0.0)
        a["cal__A_c3__" + r] = A0 * (1 + 0.01 * rng.randn(2 * n))
        if r != "rd":
            sreal = np.repeat(np.asarray(info["cov"], np.float32)[:, :1] * 0 + np.asarray(info["cov"], np.float32), 1, 1)
            a["score__%s__real" % r] = sreal.astype(np.float16)
            for m in ("ol_feedback", "ol_reset", "tf1", "noise"):
                a["score__%s__%s" % (r, m)] = (sreal[:, 1:13] + ex).astype(np.float16)
    a["cal__dA_true"], a["cal__level"], a["cal__k"] = dA, levs, ks
    a["cal__n_replaced"] = np.full(2 * n, 10)
    return a


def all_models(cfg, info, a_kwargs, b_kwargs):
    out = {}
    for c, kw in (("single_ind", a_kwargs), ("multi_60_ind_160", b_kwargs)):
        for s in (0, 1, 2):
            out[(c, s)] = synth_arrays(cfg, info, seed=s, **kw)
    return out


# ================================================================================================ toy world model (real branch VWorldModel class when importable)
def toy_model(src, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    pd, ad, A = 10, 10, 30

    class Enc(nn.Module):
        name = "dino_toy"
        emb_dim = 384
        patch_size = 16

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 384)

        def forward(self, x):
            p = torch.nn.functional.avg_pool2d(x, 16)                      # (N,3,14,14)
            return self.lin(p.flatten(2).permute(0, 2, 1))                 # (N,196,384)

    class Pro(nn.Module):
        def __init__(self, in_chans=1, emb_dim=10):
            super().__init__()
            self.emb_dim = emb_dim
            self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=1, stride=1)

        def forward(self, x):
            return self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1)

    class Pred(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.l1 = nn.Linear(dim, dim)

        def forward(self, x):
            return 0.9 * x + 0.1 * torch.tanh(self.l1(x)) + 0.05 * x.mean(1, keepdim=True)

    class Dec(nn.Module):
        def forward(self, z):                                              # (n,1,196,384) -> (n,3,224,224)
            n = z.shape[0]
            v = torch.tanh(z.reshape(n, 196, 384)[..., :3]).permute(0, 2, 1).reshape(n, 3, 14, 14)
            return torch.repeat_interleave(torch.repeat_interleave(v, 16, 2), 16, 3), None

    D = 384 + pd + ad
    enc, pro, act, pred = Enc(), Pro(1, pd), Pro(A, ad), Pred(D)
    import sys
    sys.path.insert(0, str(src))
    from models.visual_world_model import VWorldModel
    m = VWorldModel(image_size=224, num_hist=1, num_pred=1, encoder=enc, proprio_encoder=pro, action_encoder=act, decoder=Dec(), predictor=pred, proprio_dim=pd, action_dim=ad,
                    concat_dim=1, num_action_repeat=1, num_proprio_repeat=1, train_encoder=False, train_predictor=True, train_decoder=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class StubCtx:
    """Context stand-in built from synthetic arrays."""

    def __init__(self, cfg, E_levels=2, per_level=4, model=None, seed=0):
        import torch
        rng = np.random.RandomState(seed)
        self.rows, cov, fr, acts = [], [], [], []
        levs = LEVELS[:0] + ["a026", "ind", "a248"]
        for part in ("test",):
            for l in levs:
                for r in range(per_level):
                    self.rows.append({"level": l, "rank_in_level": r, "part": part, "name": "e%d" % r, "split": l + "_test", "id": len(self.rows)})
        E = len(self.rows)
        frames = np.zeros((E, 13, 224, 224, 3), np.uint8)
        covs = np.zeros((E, 13, 196), np.float16)
        for i, r in enumerate(self.rows):
            s = SIDE[r["level"]]
            c = block_cov(s)
            covs[i] = c
            base = rng.randint(0, 255, 3)
            for k in range(13):
                f = np.zeros((14, 14, 3), np.uint8) + base.astype(np.uint8)
                f.reshape(196, 3)[c > 0] = [250, 120, 30]
                f[0, 0, 0] = (k * 10) % 255
                frames[i, k] = np.repeat(np.repeat(f, 16, 0), 16, 1)
        self.frames, self.cov = frames, covs
        x = torch.as_tensor(frames).float().permute(0, 1, 4, 2, 3) / 127.5 - 1.0
        with torch.no_grad():
            tok = model.encoder(x.reshape(-1, 3, 224, 224)).reshape(E, 13, 196, 384)
        self.tokens = tok.numpy().astype(np.float16)
        self.actions = rng.randn(E, 60, 6).astype(np.float32)
        self.mask_feat = np.zeros((E, 13, 3), np.float32)
        self.fold = B.fold_of(self.rows)
        self.levels = list(cfg["levels"])
        self.ratio = RATIO
        self.eval_idx = np.arange(E)
        self.smoke = True
        self.meta = {"encoder_fingerprint": "x"}


def toy_readouts(model, ctx, cfg, seed=0):
    import torch
    from . import readouts as RO
    dev = torch.device("cpu")
    rng = np.random.RandomState(seed)
    rp = {"rp_all9": RO.RPSet(rng.randn(2, 384), rng.randn(2, 384), np.linspace(0, 1, 50)[None].repeat(2, 0), [0.0, 0.0], dev),
          "rp_ind": RO.RPSet(rng.randn(1, 384), rng.randn(1, 384), np.linspace(0, 1, 50)[None], [0.0], dev)}
    bank = rng.randn(500, 384).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    rk = RO.RKBank([bank, bank], [rng.rand(500), rng.rand(500)], 5, 256, dev)
    rd = RO.RDReadout(RO.make_decoder_fn(model), lambda rgb: rgb[..., 0] > 128, 16)
    return RO.ReadoutSet(rd=rd, rp=rp, rk=rk)


# ================================================================================================ the tests
def run(cfg, cfg2, paths):
    import torch
    from . import metrics as MT, verdict as V, readouts as RO, calib as CB, analyze as AN, prep as PR, extract as EX
    crit = cfg["criteria"]
    cfg = copy.deepcopy(cfg)
    cfg["bootstrap"]["n"] = 300

    # ---------------------------------------------------------------- config
    def t_cfg():
        for n, ok, d in B.config_checks(cfg, cfg2):
            assert ok, n
    check("config consistency (levels, conditions, seeds, approved criteria values)", t_cfg)

    def t_crit_literal():
        c = cfg["criteria"]
        assert (c["slope_drop_min"], c["c1_band"], c["c2_band"], c["c3_tol"], c["min_valid_readouts"]) == (0.2, [0.9, 1.1], [0.8, 1.2], 0.1, 2)
    check("approved thresholds are the user-confirmed literals", t_crit_literal)

    def t_cfg_counted():
        assert B.counted_readouts(cfg) == {"RD": "rd", "RP": "rp_all9", "RK": "rk"}
    check("counted readouts: RD, judged RP (all9), RK; rp_ind is reported only", t_cfg_counted)

    # ---------------------------------------------------------------- S_k
    lvl = np.array([RATIO[l] * 2500.0 for l in LEVELS])

    def t_slope_pres():
        s, n = MT.slopes(lvl, lvl)
        assert abs(s - 1) < 1e-12 and n == 0
        s2, _ = MT.slopes(7.3 * lvl, lvl)
        assert abs(s2 - 1) < 1e-12
    check("S = 1 for preserved size curve (also under a constant factor)", t_slope_pres)

    def t_slope_col():
        s, _ = MT.slopes(np.full(9, 2500.0), lvl)
        assert abs(s) < 1e-12
    check("S = 0 for collapse to a constant", t_slope_col)

    def t_slope_pow():
        s, _ = MT.slopes(lvl ** 0.5, lvl)
        assert abs(s - 0.5) < 1e-12
    check("S = 0.5 for pred ~ real^0.5; batched shape (B,K,L)", lambda: (lambda s: (abs(s[0, 0] - 0.5) < 1e-12) or (_ for _ in ()).throw(AssertionError()))(MT.slopes(np.tile(lvl ** 0.5, (3, 12, 1)), np.tile(lvl, (3, 12, 1)))[0]))

    def t_slope_zero():
        p = lvl.copy()
        p[0] = 0.0
        s, n = MT.slopes(p, lvl)
        assert n == 1 and abs(s - 1) < 1e-12, (s, n)
        p2 = lvl.copy()
        p2[:7] = 0.0
        s2, n2 = MT.slopes(p2, lvl)
        assert n2 == 7 and np.isnan(s2)
        p3 = lvl.copy()
        p3[2] = np.nan
        s3, n3 = MT.slopes(p3, lvl)
        assert n3 == 1
    check("zero / NaN predicted-area cells are excluded and counted; fewer than 3 levels -> NaN", t_slope_zero)

    def t_size_curve_pipeline():
        E = 9 * 10
        lidx = np.repeat(np.arange(9), 10)
        rng = np.random.RandomState(0)
        real = np.tile(lvl[lidx][:, None], (1, 12)) * (1 + 0.01 * rng.randn(E, 12))
        g = np.linspace(0, 0.6, 12)
        pred = np.exp((1 - g) * np.log(real) + g * np.log(2500.0))
        il = MT.boot_indices(lidx, 9, 200, np.random.RandomState(1))
        sc = MT.size_curve(pred, real, lidx, 9, il)
        assert abs(sc["point"][0] - 1.0) < 0.02 and abs(sc["point"][11] - 0.4) < 0.02, sc["point"]
        assert sc["boot"].shape == (200, 12)
        lo, hi = MT.ci(sc["boot"][:, 11])["lo"], MT.ci(sc["boot"][:, 11])["hi"]
        assert lo <= sc["point"][11] <= hi
        drop = sc["boot"][:, 0] - sc["boot"][:, 11]
        assert MT.ci(drop)["lo"] > 0.2
    check("size_curve: S_1 ~ 1, S_12 ~ 0.4 for a built-in collapse, bootstrap CI brackets the point", t_size_curve_pipeline)

    def t_boot_cluster():
        lidx = np.repeat(np.arange(3), 5)
        area = (np.arange(15)[:, None] * 100.0 + np.arange(12)[None])       # area[e,k] = 100 e + k
        il = MT.boot_indices(lidx, 3, 50, np.random.RandomState(0))
        for l, idx in enumerate(il):
            assert idx.shape == (50, 5) and np.all(lidx[idx] == l)             # resampled WITHIN the level, episodes as units
        m = MT.boot_level_means(area, il)                                      # (50,3,12)
        assert np.allclose(m[:, :, 5] - m[:, :, 0], 5.0), "frames of an episode were not resampled together"
    check("bootstrap resamples whole episodes within a level (all 12 frames together)", t_boot_cluster)

    def t_boot_se():
        rng = np.random.RandomState(0)
        x = rng.randn(60, 12) + rng.randn(60, 1) * 3.0                          # strong episode effect, frames of one episode correlated
        lidx = np.zeros(60, int)
        b = MT.boot_level_means(x, MT.boot_indices(lidx, 1, 2000, np.random.RandomState(1)))[:, 0, :].mean(1)
        se_ep = x.mean(1).std(ddof=1) / np.sqrt(60)
        assert abs(b.std() - se_ep) / se_ep < 0.15, (b.std(), se_ep)             # episode-level SE, not frame-level (which would be ~3.5x smaller)
    check("bootstrap SE equals the episode-level SE (clusters), not the frame-level one", t_boot_se)

    def t_levelmeans():
        lm = MT.level_means(np.array([[1.0, 2], [3, 4], [5, 6]]), np.array([0, 0, 2]), 3)
        assert np.allclose(lm[0], [2, 3]) and np.all(np.isnan(lm[1])) and np.allclose(lm[2], [5, 6])
    check("level_means (NaN for an empty level)", t_levelmeans)

    def t_monot():
        assert MT.monotone_violations([1, 0.9, 0.95, 0.8, 0.9], 0.02) == 2
        assert MT.monotone_violations([1, 0.9, 0.901], 0.02) == 0
    check("monotone violation count", t_monot)

    # ---------------------------------------------------------------- regions
    def t_partition():
        rng = np.random.RandomState(0)
        for _ in range(60):
            cov = (rng.rand(196) < rng.rand()).astype(np.float32) * rng.rand(196).astype(np.float32).clip(0.3, 1)
            for ratio in (0.259, 1.0, 2.479):
                lab = MT.region_labels(cov, ratio, 0.5)
                assert lab.shape == (196,) and lab.min() >= 0 and lab.max() <= 3
                assert sum((lab == r).sum() for r in range(4)) == 196
                cloth = cov >= 0.5
                assert np.all(np.isin(lab[cloth], [0, 1])) and np.all(np.isin(lab[~cloth], [2, 3]))      # exactly one region per patch, consistent with the real mask
    check("region partition covers all 196 patches exactly once (random maps, 3 ratios)", t_partition)

    def t_geom_big():
        lab = MT.region_labels(block_cov(8), 4.0, 0.5)
        assert (lab == 0).sum() == 16 and (lab == 1).sum() == 48 and (lab == 2).sum() == 0 and (lab == 3).sum() == 132
    check("big cloth (8x8, ratio 4): ID boundary 4x4 -> R1=16, R2=48, R2'=0, R3=132", t_geom_big)

    def t_geom_small():
        lab = MT.region_labels(block_cov(2), 0.25, 0.5)
        assert (lab == 0).sum() == 4 and (lab == 1).sum() == 0 and (lab == 2).sum() == 12 and (lab == 3).sum() == 180
    check("small cloth (2x2, ratio 0.25): ID boundary 4x4 -> R1=4, R2=0, R2'=12, R3=180", t_geom_small)

    def t_idb_identity():
        c = block_cov(6)
        assert np.allclose(MT.id_boundary_cov(c, 1.0), c, atol=1e-6)
        assert np.all(MT.region_labels(np.zeros(196), 2.0) == 3)
    check("ID boundary at ratio 1 is the real mask; empty frame -> all R3", t_idb_identity)

    def t_signed():
        K = 12
        real = np.tile(block_cov(8) * 0.9, (K, 1))
        lab = np.tile(MT.region_labels(block_cov(8), 4.0), (K, 1))
        assert np.all(MT.signed_excess(real, real) == 0)                                        # prediction equals reality -> 0
        erase = real.copy()
        erase[lab == 1] = 0.0                                                                   # outer ring erased
        ex = MT.signed_excess(erase, real)
        m, c = MT.region_means(ex, lab)
        assert np.all(m[:, 1] < 0) and np.allclose(m[:, 0], 0) and np.allclose(m[:, 3], 0) and np.all(np.isnan(m[:, 2]))
        lab2 = np.tile(MT.region_labels(block_cov(2), 0.25), (K, 1))
        real2 = np.tile(block_cov(2) * 0.9, (K, 1))
        fill = real2.copy()
        fill[lab2 == 2] = 0.9
        m2, _ = MT.region_means(MT.signed_excess(fill, real2), lab2)
        assert np.all(m2[:, 2] > 0) and np.allclose(m2[:, 3], 0)
    check("signed change: 0 when pred == real; negative in R2 for an erase; positive in R2' for a fill; empty region -> NaN", t_signed)

    def t_persist_sign():
        K = 12
        s0 = block_cov(8)
        sk = np.tile(block_cov(6), (K, 1))                                                      # the real cloth shrinks over time
        pers = np.tile(s0, (K, 1))
        ex = MT.signed_excess(pers, sk)
        assert np.all(ex.sum(1) > 0)
    check("persistence baseline: positive signed change where the real cloth shrank", t_persist_sign)

    def t_sd():
        sd = MT.signed_distance(block_cov(6), 0.5)
        c = block_cov(6).reshape(14, 14)
        i_in_edge, i_out_adj, i_center = 4 * 14 + 4, 3 * 14 + 4, 7 * 14 + 7
        assert sd[i_in_edge] == -1.0 and sd[i_out_adj] == 1.0 and sd[i_center] < -2.0 and sd[0] > 3
        assert np.all(np.isnan(MT.signed_distance(np.zeros(196))))
        s, cnt = MT.sd_curve(np.ones((1, 196)), sd[None], 4)
        assert cnt.sum() == 196 and s.sum() == 196 and cnt[4 - 1] > 0 and cnt[4 + 1] > 0
    check("signed distance to the real edge (-1 inside edge, +1 outside neighbour), binning", t_sd)

    def t_flip():
        real = np.tile(block_cov(6), (3, 1))
        pred = np.zeros_like(real)
        e, f = MT.flip_rates(pred, 0.5, real)
        assert np.allclose(e, 1.0) and np.allclose(f, 0.0)
        e2, f2 = MT.flip_rates(np.ones_like(real), 0.5, real)
        assert np.allclose(e2, 0.0) and np.allclose(f2, 1.0)
    check("erase / fill rates", t_flip)

    # ---------------------------------------------------------------- calibration evaluators
    def t_c1():
        ok = MT.c1_eval(lvl, lvl * 1.05, crit["c1_band"])
        assert ok["pass"]
        bad = MT.c1_eval(lvl * np.linspace(1, 3, 9), lvl, crit["c1_band"])
        assert not bad["pass"]
        flat = MT.c1_eval(np.full(9, 2500.0), lvl, crit["c1_band"])
        assert not flat["pass_slope"]
    check("C1 evaluator: passes for a faithful readout, fails for a tilted or flat one", t_c1)

    def t_c2c3():
        assert MT.c2_eval([-95.0, -105], [-100.0, -100], crit["c2_band"])["pass"]
        assert not MT.c2_eval([-50.0, -40], [-100.0, -100], crit["c2_band"])["pass"]
        assert not MT.c2_eval([0.0, 0], [0.0, 0], crit["c2_band"])["pass"] and MT.c2_eval([0.0], [0.0], crit["c2_band"])["status"] == "not_evaluable"
        assert MT.c3_eval([101.0, 99], [100.0, 100], crit["c3_tol"])["pass"]
        assert not MT.c3_eval([130.0, 125], [100.0, 100], crit["c3_tol"])["pass"]
    check("C2 / C3 evaluators incl. not_evaluable when the known change is zero", t_c2c3)

    # ---------------------------------------------------------------- readouts
    def t_pav():
        y = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
        out = RO.pav_increasing(y, np.ones(5))
        assert np.all(np.diff(out) >= -1e-12) and abs(out.sum() - y.sum()) < 1e-9 and abs(out[1] - 2.5) < 1e-12
        w = RO.pav_increasing(np.array([3.0, 1.0]), np.array([1.0, 3.0]))
        assert np.allclose(w, 1.5)
    check("PAV isotonic regression (monotone, mean-preserving, weighted)", t_pav)

    def synth_tokens(n_eps, seed):
        rng = np.random.RandomState(seed)
        mu_f, mu_b = rng.randn(384), rng.randn(384)
        tok, cov = [], []
        for i in range(n_eps):
            c = block_cov(SIDE[LEVELS[i % 9]])
            cov.append(np.repeat(c[None], 13, 0))
            t = np.where(c[None, :, None] > 0, mu_f, mu_b) + 1.2 * rng.randn(13, 196, 384)
            tok.append(t.astype(np.float32))
        return np.stack(tok), np.stack(cov), (mu_f, mu_b)

    def t_fit_rp():
        tok, cov, _ = synth_tokens(30, 0)
        fit = RO.fit_rp(lambda: iter([(tok[:15].reshape(-1, 196, 384), cov[:15].reshape(-1, 196)), (tok[15:].reshape(-1, 196, 384), cov[15:].reshape(-1, 196))]), cfg["readout_impl"]["rp"])
        assert abs(np.linalg.norm(fit["mu_fg"]) - 1) < 1e-9 and fit["youden_j"] > 0.8
        assert np.all(np.diff(fit["ky"]) >= -1e-9) and fit["ky"][0] < 0.2 and fit["ky"][-1] > 0.8
        # held-out episodes: area from the calibrated map ~ true area
        tok2, cov2, _ = synth_tokens(30, 0)
        t2 = tok2[10:12].reshape(-1, 196, 384)
        rp = RO.RPSet(fit["mu_fg"][None], fit["mu_bg"][None], fit["ky"][None], [fit["tau"]], torch.device("cpu"))
        r = rp.read(torch.as_tensor(t2), torch.zeros(t2.shape[0], dtype=torch.long))
        true = cov2[10:12].reshape(-1, 196).sum(1) * 256
        assert abs(r["area"].numpy().sum() / true.sum() - 1) < 0.05, (r["area"].numpy().sum(), true.sum())
    check("RP fit on synthetic tokens: unit prototypes, monotone f-map, Youden J, held-out area within 5 %", t_fit_rp)

    def t_rp_apply_match():
        tok, cov, _ = synth_tokens(4, 1)
        fit = RO.fit_rp(lambda: iter([(tok.reshape(-1, 196, 384), cov.reshape(-1, 196))]), cfg["readout_impl"]["rp"])
        s = RO.score_np(tok[0], fit["mu_fg"], fit["mu_bg"])
        rp = RO.RPSet(np.stack([fit["mu_fg"]] * 2), np.stack([fit["mu_bg"]] * 2), np.stack([fit["ky"]] * 2), [fit["tau"]] * 2, torch.device("cpu"))
        r = rp.read(torch.as_tensor(tok[0]), torch.tensor([0] * 6 + [1] * 7))
        assert np.allclose(r["score"].numpy(), s, atol=1e-4)
        assert np.allclose(r["area"].numpy(), r["cov_hat"].numpy().sum(1) * 256, atol=1e-3)
    check("RPSet.read equals the numpy score; area = 256 * sum f(s); fold-indexed parameter sets", t_rp_apply_match)

    def t_rk():
        tok, cov, _ = synth_tokens(20, 2)
        bank, bc = RO.sample_bank(lambda e: tok[e], lambda e: cov[e], list(range(10)), 13, 4000, 0)
        assert bank.shape == (4000, 384) and bc.shape == (4000,) and abs(np.linalg.norm(bank[0].astype(np.float32)) - 1) < 1e-2
        rk = RO.RKBank([bank], [bc], 7, 512, torch.device("cpu"))
        t2 = tok[15:17].reshape(-1, 196, 384)
        r = rk.read(torch.as_tensor(t2), torch.zeros(t2.shape[0], dtype=torch.long))
        true = cov[15:17].reshape(-1, 196).sum(1) * 256
        assert abs(r["area"].numpy().sum() / true.sum() - 1) < 0.1
    check("RK bank sampling and kNN coverage: held-out area within 10 %", t_rk)

    def t_bank_uniq():
        tok = np.random.RandomState(5).randn(4, 13, 196, 3).astype(np.float32)
        cv = np.arange(4 * 13 * 196, dtype=np.float32).reshape(4, 13, 196) % 7 / 7
        b, c = RO.sample_bank(lambda e: tok[e], lambda e: cv[e], [0, 1, 2, 3], 13, 500, 0)
        # every bank row must come from a distinct (episode, frame, patch): unnormalised tokens are unique, so normalised rows are checked through the coverage-token link
        flat = (tok.reshape(-1, 3) / np.linalg.norm(tok.reshape(-1, 3), axis=1, keepdims=True)).astype(np.float16)
        idx = {tuple(r): i for i, r in enumerate(map(tuple, flat))}
        ids = [idx.get(tuple(r)) for r in map(tuple, b)]
        assert None not in ids and len(set(ids)) == len(ids) == 500
        assert np.allclose(cv.reshape(-1)[ids], np.asarray(c, np.float32), atol=1e-3)
    check("sample_bank draws without replacement and keeps token-coverage alignment", t_bank_uniq)

    def t_rd():
        dec = lambda z: np.zeros((z.shape[0], 224, 224, 3), np.uint8)
        mk = lambda rgb: np.ones((224, 224), bool)
        r = RO.RDReadout(dec, mk, 3).read(torch.zeros(7, 196, 384))
        assert r["area"].shape == (7,) and np.allclose(r["area"].numpy(), 224 * 224)
    check("RD readout: decoder -> mask -> pixel area (injected functions, batching)", t_rd)

    # ---------------------------------------------------------------- split disjointness
    def synth_rows():
        rows = []
        for part, levels, n in (("train", ["a060", "ind", "a160"], 20), ("test", LEVELS, 10)):
            for l in levels:
                for r in range(n):
                    rows.append({"part": part, "level": l, "rank_in_level": r, "name": "e%d" % r, "split": "%s_%s" % (l, part)})
        return rows

    def t_split():
        rows = synth_rows()
        ss = PR.source_sets(rows)
        f0, f1, ind = set(ss["all9_f0"]), set(ss["all9_f1"]), set(ss["ind_train"])
        test = {i for i, r in enumerate(rows) if r["part"] == "test"}
        assert not (f0 & f1) and (f0 | f1) == test and ind and all(rows[i]["part"] == "train" and rows[i]["level"] == "ind" for i in ind)
        assert not (ind & test)
        fold = B.fold_of(rows)
        for i in test:                                                   # an evaluated episode of fold g is read with params from fold 1-g: never its own source
            used = ss["all9_f%d" % (1 - fold[i])]
            assert i not in used and i in ss["all9_f%d" % fold[i]]
        for lv in LEVELS:                                                 # each level appears in both source sets
            assert any(rows[i]["level"] == lv for i in f0) and any(rows[i]["level"] == lv for i in f1)
    check("split disjointness: fold 0/1 source sets disjoint, evaluated episode never in its own source, ind source from the train part", t_split)

    def t_split_assert_fn():
        rows = synth_rows()
        ss = PR.source_sets(rows)
        assert PR.assert_source_disjoint(rows, ss)
        bad = copy.deepcopy(ss)
        bad["all9_f1"] = bad["all9_f1"] + [bad["all9_f0"][0]]
        try:
            PR.assert_source_disjoint(rows, bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("overlap not detected")
        bad2 = copy.deepcopy(ss)
        bad2["ind_train"] = bad2["ind_train"] + [bad2["all9_f0"][0]]
        try:
            PR.assert_source_disjoint(rows, bad2)
        except AssertionError:
            return
        raise AssertionError("test row in ind source not detected")
    check("assert_source_disjoint raises on overlapping fold sets and on a test row in the ind source", t_split_assert_fn)

    def t_split_fit_assert():
        rows = synth_rows()
        tok = np.random.RandomState(0).randn(len(rows), 13, 196, 8).astype(np.float16)
        cv = np.zeros((len(rows), 13, 196), np.float16)
        for i, r in enumerate(rows):
            cv[i] = block_cov(SIDE[r["level"]] if r["level"] in SIDE else 5)
        tok4 = np.zeros((len(rows), 13, 196, 384), np.float16)
        tok4[..., :8] = tok
        arrs, meta = PR.fit_all(cfg, rows, tok4, cv, bank_patches=500, log_fn=lambda *a: None)
        assert arrs["rp_all9_mu_fg"].shape == (2, 384) and arrs["rk_bank_0"].shape == (500, 384) and "rp_ind_mu_fg" in arrs
        assert meta["source_sets"]["all9_f0"] == 45 and meta["source_sets"]["ind_train"] == 20
    check("fit_all on synthetic rows produces both fold parameter sets, the ind set and two banks", t_split_fit_assert)

    # ---------------------------------------------------------------- coverage / cache
    def t_cov():
        m = np.zeros((224, 224), bool)
        m[10:50, 20:100] = True
        c = PR.patch_cov(m)
        assert abs(c.sum() * 256 - m.sum()) < 1e-3 and c.shape == (196,)
        fr = np.zeros((2, 3, 224, 224, 3), np.uint8)
        out = PR.compute_cov(fr, lambda f: np.ones((224, 224), bool))
        assert out.dtype == np.float16 and np.all(out == 1)
        c2 = PR.patch_cov(np.random.RandomState(0).rand(224, 224) < 0.37)
        assert np.all(np.asarray(c2.astype(np.float16), np.float32) == c2)                  # k/256 exact in fp16
    check("patch coverage sums to the pixel mask area exactly; fp16 storage is lossless", t_cov)

    def t_cov_cv2():
        try:
            import cv2  # noqa: F401
        except ImportError:
            return "skip"
        from exp002.masks import cloth_mask
        f = np.zeros((224, 224, 3), np.uint8)
        f[:] = (200, 100, 40)                                                                  # orange-ish RGB
        f[:60] = (30, 30, 30)
        m = cloth_mask(f, cfg2["mask"])
        c = PR.patch_cov(m)
        assert abs(c.sum() * 256 - m.sum()) < 1e-3
    check("cv2 HSV mask (002 rule) -> patch coverage consistent (skipped without cv2)", t_cov_cv2)

    def t_check_cache():
        d = Path(tempfile.mkdtemp())
        rows = [{"part": "test", "level": "ind", "rank_in_level": i, "name": "a", "split": "s"} for i in range(2)]
        B.write_json(rows, d / "episodes.json")
        np.save(d / "tokens_dino.npy", np.zeros((2, 13, 196, 384), np.float16))
        np.save(d / "frames_u8.npy", np.zeros((2, 13, 224, 224, 3), np.uint8))
        np.save(d / "mask_feat.npy", np.zeros((2, 13, 3), np.float32))
        np.save(d / "actions_raw.npy", np.zeros((2, 60, 6), np.float32))
        assert PR.check_cache(d)["n_rows"] == 2
        np.save(d / "tokens_dino.npy", np.zeros((2, 13, 196, 384), np.float32))
        try:
            PR.check_cache(d)
        except AssertionError:
            return
        raise AssertionError("wrong dtype accepted")
    check("cache content assertions pass for the expected layout and reject a wrong dtype", t_check_cache)

    # ---------------------------------------------------------------- calibration pipeline with ideal / broken readouts
    def cal_world(seed=0, n_levels_eps=6):
        """Synthetic cache: tokens channel 0 = coverage, channel 1 = constant, channel 2 = noise; two folds; levels a248 (big), a026 (small), ind, a160, a200."""
        rng = np.random.RandomState(seed)
        lv = ["a248", "a026", "ind", "a160", "a200"]
        rows, cov, tok = [], [], []
        for l in lv:
            for r in range(n_levels_eps):
                rows.append({"level": l, "rank_in_level": r, "part": "test"})
                cv = np.repeat(block_cov(SIDE[l])[None], 13, 0)
                t = np.zeros((13, 196, 4), np.float32)
                t[..., 0] = cv
                t[..., 1] = 1.0
                t[..., 2] = rng.randn(13, 196) * 0.1
                cov.append(cv)
                tok.append(t)
        return rows, np.stack(cov), np.stack(tok), B.fold_of(rows)

    def make_cal(rows, cov, tok, fold, err):
        items = []
        for i, r in enumerate(rows):
            if r["level"] in ("a248", "a026"):
                for k in (1, 4, 8, 12):
                    items.append({"ep": i, "level": r["level"], "k": k, "kind": "erase" if r["level"] == "a248" else "fill", "fold": int(fold[i])})
        test_rows = list(range(len(rows)))

        def cands(it):
            p = [j for j in test_rows if fold[j] == it["fold"] and j != it["ep"]]
            return [j for j in p if RATIO[rows[j]["level"]] >= 1.0] if it["kind"] == "fill" else p
        cs = CB.build_cal_set(items, lambda e, k: tok[e, k], lambda e, k: cov[e, k], cands, lambda it: RATIO[it["level"]], err, 0.5, 0.99, 0)
        return items, cs

    def eval_readout(read, items, cs):
        A0, A2, A3 = read(cs["z_base"]), read(cs["z_c2"]), read(cs["z_c3"])
        return CB.evaluate_cal(A0, A2, A3, cs["dA_true"], [it["level"] for it in items], [it["k"] for it in items], crit, ["a248", "a026"])

    def t_transplant():
        rows, cov, tok, fold = cal_world()
        err = np.random.RandomState(1).randn(4, 12, 196, 4).astype(np.float32) * 0.01
        items, cs = make_cal(rows, cov, tok, fold, err)
        assert cs["z_c3"].shape == cs["z_base"].shape and cs["err_ep"].max() < 4
        for j, it in enumerate(items):
            zb, zm = cs["z_base"][j], cs["z_c2"][j]
            changed = np.where(np.abs(zb - zm).sum(-1) > 0)[0]
            lab = MT.region_labels(cov[it["ep"], it["k"]], RATIO[it["level"]])
            tgt = 1 if it["kind"] == "erase" else 2
            assert np.all(lab[changed] == tgt)                                                       # only the intended region is touched
            assert len(changed) == cs["n_replaced"][j]
            exp = 256 * (zm[changed, 0].sum() - zb[changed, 0].sum())                                 # token channel 0 IS the coverage
            assert abs(cs["dA_true"][j] - exp) < 1e-3
            if it["kind"] == "erase":
                assert cs["dA_true"][j] <= 0 and np.all(zm[changed, 0] == 0)
            else:
                assert cs["dA_true"][j] >= 0 and np.all(zm[changed, 0] >= 0.99)
        assert sum(cs["n_replaced"][[j for j, it in enumerate(items) if it["kind"] == "erase"]]) > 0
        assert sum(cs["n_replaced"][[j for j, it in enumerate(items) if it["kind"] == "fill"]]) > 0
    check("C2 transplant: only R2 (erase) / R2' (fill) patches change, donors from other episodes of the same fold, known dA = 256 * sum(donor cov - own cov)", t_transplant)

    def t_donor_fold():
        rows, cov, tok, fold = cal_world()
        # tag every episode's tokens with its index in channel 3 and check donors come from the same fold and not the item itself
        tok = tok.copy()
        for i in range(len(rows)):
            tok[i, :, :, 3] = i
        err = np.zeros((2, 12, 196, 4), np.float32)
        items, cs = make_cal(rows, cov, tok, fold, err)
        for j, it in enumerate(items):
            ch = np.where(np.abs(cs["z_base"][j] - cs["z_c2"][j]).sum(-1) > 0)[0]
            don = cs["z_c2"][j][ch, 3].astype(int)
            assert len(set(fold[don])) <= 1 and (len(don) == 0 or fold[don[0]] == it["fold"]) and np.all(don != it["ep"])
    check("donors are other episodes of the same fold (never the item, never the other fold)", t_donor_fold)

    def t_cal_ideal_broken():
        rows, cov, tok, fold = cal_world()
        err = np.random.RandomState(1).randn(6, 12, 196, 4).astype(np.float32) * 0.01
        err[..., 3] = 0
        items, cs = make_cal(rows, cov, tok, fold, err)
        ideal = lambda z: 256.0 * z[..., 0].sum(1)                                   # reads coverage linearly
        r = eval_readout(ideal, items, cs)
        assert r["c2_pass"] and r["c3_pass"], r
        blind = lambda z: np.full(z.shape[0], 256.0 * 30)                             # insensitive to the transplant
        rb = eval_readout(blind, items, cs)
        assert not rb["c2_pass"] and rb["c3_pass"]
        noisy = lambda z: 256.0 * (z[..., 0] > 0.0).sum(1).astype(float)             # counts every noisy background patch
        rn = eval_readout(noisy, items, cs)
        assert not rn["c3_pass"]
        half = lambda z: 0.5 * 256.0 * z[..., 0].sum(1)
        rh = eval_readout(half, items, cs)
        assert not rh["c2_pass"]
        for name, d in (("blind", rb), ("noisy", rn), ("half", rh)):
            assert not (d["c2_pass"] and d["c3_pass"]), name
    check("C2/C3: an ideal readout PASSES; blind, noise-counting and half-scale readouts FAIL", t_cal_ideal_broken)

    def t_c3_zero_err():
        rows, cov, tok, fold = cal_world()
        items, cs = make_cal(rows, cov, tok, fold, np.zeros((2, 12, 196, 4), np.float32))
        assert np.allclose(cs["z_c3"], cs["z_base"])
    check("C3 with zero error leaves the tokens unchanged", t_c3_zero_err)

    def t_c1_in_analysis():
        c2, info = synth_world(cfg, cfg2)
        a = synth_arrays(c2, info)
        assert AN.calibration_block(a, "rk", info, c2)["valid"]
        a["area__rk__real"] = a["area__rk__real"] * 1.3
        assert not AN.calibration_block(a, "rk", info, c2)["c1_pass"]
        a2 = synth_arrays(c2, info, break_readouts=("rp_all9",))
        assert not AN.calibration_block(a2, "rp_all9", info, c2)["valid"]
    check("analysis calibration_block: valid for ideal arrays, C1 fails at x1.3 bias, C2 fails for a broken readout", t_c1_in_analysis)

    # ---------------------------------------------------------------- verdicts
    def pa(drop=0.5, lo=0.3, seeds=(0, 1, 2), readouts=("RD", "RP", "RK")):
        return {s: {r: {"drop": drop, "ci_lo": lo} for r in readouts} for s in seeds}

    def t_ha():
        assert V.h020a(["RD", "RP", "RK"], pa(), crit)["status"] == V.MET
        assert V.h020a(["RD", "RP", "RK"], pa(0.1, 0.05), crit)["status"] == V.NOT_MET
        assert V.h020a(["RD", "RP", "RK"], pa(0.5, -0.01), crit)["status"] == V.NOT_MET
        p = pa()
        p[1]["RK"]["drop"] = 0.19
        assert V.h020a(["RD", "RP", "RK"], p, crit)["status"] == V.NOT_MET
        assert V.h020a(["RP"], pa(), crit)["status"] == V.NA
        assert V.h020a([], pa(), crit)["status"] == V.NA
        assert V.h020a(["RP", "RK"], pa(seeds=(0, 1)), crit)["status"] == V.NA
        p = pa()
        p[2]["RP"]["drop"] = None
        assert V.h020a(["RP", "RK"], p, crit)["status"] == V.NA
        assert V.h020a(["RP", "RK"], pa(0.2, 0.01), crit)["status"] == V.MET            # exactly at the threshold
        assert V.h020a(["RK", "RP"], p, crit)["interpretation"] is None
    check("H020-a branches: met / not_met (drop, CI, one seed) / not_evaluable (valid < 2, seeds < 3, NaN), threshold inclusive", t_ha)

    def pb(lo=0.1, seeds=(0, 1, 2), mlo=0.1, with_matched=True):
        d = {"large_D1": {"mean": 0.3, "lo": lo}, "large_D3": {"mean": 0.3, "lo": lo}, "small_D": {"mean": 0.3, "lo": lo}}
        if with_matched:
            d["matched"] = {k: {"mean_diff": 0.2, "lo": mlo} for k in ("large_D1", "large_D3", "small_D")}
        return {s: {"RP": copy.deepcopy(d), "RK": copy.deepcopy(d)} for s in seeds}

    def t_hb():
        h = V.h020b(["RD", "RP", "RK"], pb())
        assert h["status"] == V.MET and h["original_criterion_only"]["status"] == V.MET
        assert V.h020b(["RP", "RK"], pb(-0.01))["status"] == V.NOT_MET
        assert V.h020b(["RD", "RK"], pb())["status"] == V.NA
        assert V.h020b(["RP", "RK"], pb(seeds=(0, 1)))["status"] == V.NA
        p = pb()
        p[0]["RK"]["small_D"]["lo"] = -0.2
        assert V.h020b(["RP", "RK"], p)["status"] == V.NOT_MET
        p[0]["RK"]["small_D"]["lo"] = None
        assert V.h020b(["RP", "RK"], p)["status"] == V.NA
    check("H020-b branches: met / not_met / not_evaluable (RP or RK invalid, seeds, NaN)", t_hb)

    def t_hb_control():
        h = V.h020b(["RP", "RK"], pb(mlo=-0.05))
        assert h["status"] == V.NOT_MET and h["original_criterion_only"]["status"] == V.MET        # original passes, matched control does not
        p = pb()
        p[1]["RP"]["matched"]["large_D3"]["lo"] = -0.01
        assert V.h020b(["RP", "RK"], p)["status"] == V.NOT_MET
        h2 = V.h020b(["RP", "RK"], pb(with_matched=False))
        assert h2["status"] == V.NA and h2["original_criterion_only"]["status"] == V.MET and h2["criterion_met"] is None
        p = pb()
        p[2]["RK"]["matched"]["small_D"] = {"mean_diff": None, "lo": None}
        assert V.h020b(["RP", "RK"], p)["status"] == V.NA
    check("H020-b with the ID-size control: matched lower bound <= 0 -> not_met although the original passes; missing/NaN control -> not_evaluable", t_hb_control)

    def t_hc():
        band = [0.9, 1.1]
        assert V.h020c_label(1.0, 2.5, band) == "converged_to_ID" and V.h020c_label(0.5, 2.5, band) == "overshoot"
        assert V.h020c_label(1.6, 2.5, band) == "compressed" and V.h020c_label(2.7, 2.5, band) == "no_compression"
        assert V.h020c_label(1.5, 0.26, band) == "overshoot" and V.h020c_label(0.5, 0.26, band) == "compressed" and V.h020c_label(0.2, 0.26, band) == "no_compression"
        assert V.h020c_label(float("nan"), 2.0, band) == "na"
    check("H020-c descriptive labels (converged / overshoot / compressed / no_compression / na)", t_hc)

    def t_branches():
        met, nm, na = {"status": V.MET}, {"status": V.NOT_MET}, {"status": V.NA}
        assert V.outcome_branches(3, 2, met, met, {}, False)["primary"] == "B1_valid_ge2_a_and_b_hold"
        assert V.outcome_branches(1, 2, na, na, {}, False)["primary"] == "B5_unresolved_valid_lt_2"
        assert V.outcome_branches(3, 2, met, nm, {}, False)["primary"] == "B4_a_holds_b_not"
        assert V.outcome_branches(3, 2, nm, nm, {"RD": True, "RP": False, "RK": False}, False)["primary"] == "B2_only_RD_drops"
        assert V.outcome_branches(2, 2, nm, nm, {"RD": False, "RP": True, "RK": True}, True)["primary"] == "B3_RP_RK_drop_RD_fails_C3"
        assert V.outcome_branches(3, 2, nm, nm, {"RD": True, "RP": True, "RK": True}, False)["primary"] == "no_branch_matched"
        assert V.outcome_branches(3, 2, met, na, {}, False)["primary"] == "B4x_a_holds_b_not_evaluable"
    check("outcome-table branch labels (B1..B5, no match)", t_branches)

    # ---------------------------------------------------------------- analysis integration on a synthetic world
    def run_world(a_kw, b_kw, pilot=False, per_level=6, smoke=False):
        c2, info = synth_world(cfg, cfg2, per_level=per_level)
        c2["pilot"] = pilot
        res = AN.analyze_core(c2, all_models(c2, info, a_kw, b_kw), info, log_fn=lambda *a: None)
        return AN.finalize(c2, res, info, smoke), c2, info

    world = {}

    def t_world_met():
        res, c2, info = run_world({"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False})
        world["res"], world["cfg"], world["info"] = res, c2, info
        v = res["verdicts_main"]
        a = v["primary"]["H020-a"]
        assert a["status"] == V.MET and a["n_valid"] == 3, a
        assert v["primary"]["H020-b"]["status"] == V.MET, v["primary"]["H020-b"]
        assert v["primary"]["branch"]["primary"] == "B1_valid_ge2_a_and_b_hold"
        assert v["exploratory_condition_b"]["H020-a"]["status"] == V.NOT_MET           # the preserved condition does not drop
        S = res["models"]["single_ind"]["0"]["readouts"]["rk"]["ol_feedback"]["S"]
        assert abs(S[0] - 1) < 0.02 and abs(S[11] - 0.5) < 0.03, S
        Sp = res["models"]["single_ind"]["0"]["readouts"]["rk"]["persistence"]["S"]
        assert abs(Sp[0] - 1) < 1e-9 and abs(Sp[11] - 1) < 1e-9                         # persistence copies the (constant) real frames: slope 1 here
    check("analysis end to end (synthetic): drift world -> H020-a and H020-b criterion_met, preserved condition criterion_not_met", t_world_met)

    def t_world_labels():
        res = world["res"]
        lab = res["verdicts_main"]["primary"]["H020-c_labels_k12"]["RK"]["0"]
        assert lab["ind"] == "reference" and lab["a248"] == "compressed" and lab["a026"] == "compressed", lab
        sd = res["seed_sd"]["multi_60_ind_160"]["rk"]["ol_feedback"]["S12"]
        assert sd["sd_ddof1"] is not None and sd["sd_ddof1"] < 0.05
        rg = res["models"]["single_ind"]["0"]["regions"]["rk"]["ol_feedback"]
        assert rg["Q_by_level"]["a248"]["R2"] < -0.4 and rg["Q_by_level"]["a026"]["R2p"] > 0.4
        assert rg["H020b_differences"]["large_D1"]["lo"] > 0
        assert res["interpretation"] is None and res["verdicts_main"]["primary"]["interpretation"] is None
    check("analysis: H020-c labels, (b) seed sd, region means with the built-in effect, interpretation null", t_world_labels)

    def t_world_invalid():
        c2, info = synth_world(cfg, cfg2)
        c2["pilot"] = False
        ms = {}
        for (c, s), a in all_models(c2, info, {"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False}).items():
            ms[(c, s)] = a
        for s in (0, 1, 2):
            ms[("single_ind", s)] = synth_arrays(c2, info, seed=s, break_readouts=("rd", "rk"))
        res = AN.finalize(c2, AN.analyze_core(c2, ms, info, log_fn=lambda *a: None), info, False)
        p = res["verdicts_main"]["primary"]
        assert p["valid_readouts"] == ["RP"] and p["H020-a"]["status"] == V.NA and p["H020-b"]["status"] == V.NA
        assert p["branch"]["primary"] == "B5_unresolved_valid_lt_2"
    check("fewer than 2 valid readouts -> H020-a (and H020-b) not_evaluable, branch B5", t_world_invalid)

    def t_world_b3():
        c2, info = synth_world(cfg, cfg2)
        c2["pilot"] = False
        ms = all_models(c2, info, {"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False})
        for s in (0, 1, 2):
            a = ms[("single_ind", s)]
            a["cal__A_c3__rd"] = a["cal__A0__rd"] * 1.5                          # the decoder fails C3
        res = AN.finalize(c2, AN.analyze_core(c2, ms, info, log_fn=lambda *a: None), info, False)
        p = res["verdicts_main"]["primary"]
        assert p["valid_readouts"] == ["RP", "RK"] and p["RD_failed_C3_in_some_seed"] and "B3_RP_RK_drop_RD_fails_C3" in p["branch"]["matched"]
        assert p["H020-a"]["status"] == V.MET
    check("RD failing C3 while RP/RK drop: validity excludes RD, branch B3 is matched", t_world_b3)

    def t_world_rd_only():
        c2, info = synth_world(cfg, cfg2)
        c2["pilot"] = False
        ms = all_models(c2, info, {"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False})
        for s in (0, 1, 2):
            a = ms[("single_ind", s)]
            for r in ("rp_all9", "rp_ind", "rk"):
                a["area__%s__ol_feedback" % r] = a["area__%s__real" % r][:, 1:13].copy()
        res = AN.finalize(c2, AN.analyze_core(c2, ms, info, log_fn=lambda *a: None), info, False)
        p = res["verdicts_main"]["primary"]
        assert p["H020-a"]["status"] == V.NOT_MET and "B2_only_RD_drops" in p["branch"]["matched"], p["branch"]
    check("RD drops, RP/RK do not: H020-a criterion_not_met over all valid readouts, branch B2 matched", t_world_rd_only)

    def t_ctrl_generic_blur():
        """identical edge-blur statistics on ind and OOD cloth: the original criterion passes, the matched criterion does not."""
        def blur(info):
            sd = info["sd"]
            return np.where(sd == -1.0, -0.5, np.where(sd == 1.0, 0.5, 0.0))
        c2, info = synth_world(cfg, cfg2)
        c2["pilot"] = False
        ms = {}
        for c in ("single_ind", "multi_60_ind_160"):
            for s in (0, 1, 2):
                ms[(c, s)] = synth_arrays(c2, info, seed=s, b_effect=False, ex_fn=blur)
        res = AN.finalize(c2, AN.analyze_core(c2, ms, info, log_fn=lambda *a: None), info, False)
        hb = res["verdicts_main"]["primary"]["H020-b"]
        assert hb["original_criterion_only"]["status"] == V.MET, hb["per_seed"]["0"]
        assert hb["status"] == V.NOT_MET, hb["per_seed"]["0"]
        m = res["models"]["single_ind"]["0"]["regions"]["rk"]["ol_feedback"]["H020b_matched"]
        assert m["large_D1"]["lo"] <= 0 and m["large_D1"]["n_ctrl_episodes"] == 6
        assert res["verdicts_main"]["primary"]["branch"]["primary"] != "B1_valid_ge2_a_and_b_hold"
    check("ID-size control (a): generic edge blur with the same statistics on ind and OOD -> original criterion passes, new criterion NOT met", t_ctrl_generic_blur)

    def t_ctrl_genuine():
        res = world["res"]
        hb = res["verdicts_main"]["primary"]["H020-b"]
        assert hb["status"] == V.MET and hb["original_criterion_only"]["status"] == V.MET
        for r in ("rp_all9", "rk"):
            m = res["models"]["single_ind"]["0"]["regions"][r]["ol_feedback"]["H020b_matched"]
            assert all(m[k]["lo"] > 0 and abs(m[k]["mean_diff"] - 0.5) < 0.05 for k in ("large_D1", "large_D3", "small_D")), m
            assert "noise" in res["models"]["single_ind"]["0"]["regions"][r] and "H020b_matched" in res["models"]["single_ind"]["0"]["regions"][r]["noise"]
            assert "ol_reset" in res["models"]["single_ind"]["0"]["regions"][r] and "tf1" in res["models"]["single_ind"]["0"]["regions"][r]
    check("ID-size control (b): genuine erase outside the ID boundary (big) and fill (small) -> matched differences ~0.5, new criterion met; ol_reset/tf1/noise also reported", t_ctrl_genuine)

    def t_ctrl_missing():
        c2, info = synth_world(cfg, cfg2, drop_levels=("ind",))
        c2["pilot"] = False
        assert len(info["ind_idx"]) == 0
        res = AN.finalize(c2, AN.analyze_core(c2, all_models(c2, info, {"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False}), info, log_fn=lambda *a: None), info, False)
        m = res["models"]["single_ind"]["0"]["regions"]["rk"]["ol_feedback"]["H020b_matched"]
        assert m["large_D1"]["lo"] is None
        hb = res["verdicts_main"]["primary"]["H020-b"]
        assert hb["status"] == V.NA and hb["criterion_met"] is None
    check("ID-size control (c): no ind control episodes -> matched difference null, H020-b not_evaluable", t_ctrl_missing)

    def t_ctrl_paired_boot():
        x = np.arange(10.0)
        y = np.stack([np.arange(8) * 10.0, np.arange(8) * 10.0 + 1.0], 1)          # the two fake ratios of ind episode e: 10e and 10e + 1
        o = AN.boot_matched(x, y, 400, np.random.RandomState(0), return_idx=True)
        iy = o["_iy"]
        assert iy.shape == (400, 8) and iy.min() >= 0 and iy.max() <= 7
        yy = y[iy]                                                                   # (400, 8, 2)
        assert np.allclose(yy[:, :, 1] - yy[:, :, 0], 1.0)                           # both ratios of a resampled ind episode travel together
        assert abs(o["mean_diff"] - (x.mean() - y.mean())) < 1e-12 and o["n_ctrl_episodes"] == 8
        # a NaN column entry keeps the episode (pooled over the available ratios); an all-NaN episode is dropped from the clusters
        y2 = y.copy()
        y2[0, 0] = np.nan
        y2[1] = np.nan
        o2 = AN.boot_matched(x, y2, 50, np.random.RandomState(0))
        assert o2["n_ctrl_episodes"] == 7
    check("ID-size control (d): ind episodes are resampled as clusters keeping both fake ratios together; pooled point estimate; all-NaN episodes dropped", t_ctrl_paired_boot)

    def t_ctrl_labels_fake():
        c2, info = synth_world(cfg, cfg2)
        ind = info["ind_idx"]
        assert len(ind) == 6 and info["ctrl_labels"]["large"].shape == (6, 2, 12, 196) and info["ctrl_labels"]["small"].shape == (6, 2, 12, 196)
        lab = info["ctrl_labels"]["large"][0, 1, 0]                                    # a248 ratio on an ind cloth (6x6): the ID boundary is inside the cloth -> R2 exists, R2' empty
        assert (lab == 1).sum() > 0 and (lab == 2).sum() == 0 and (lab == 0).sum() > 0
        lab_s = info["ctrl_labels"]["small"][0, 0, 0]                                  # a026 ratio: ID boundary outside the cloth -> R2' exists, R2 empty
        assert (lab_s == 2).sum() > 0 and (lab_s == 1).sum() == 0
        assert np.array_equal(lab, MT.region_labels(block_cov(6), RATIO["a248"]))
        res = AN.analyze_core(c2, {("single_ind", 0): synth_arrays(c2, info)}, info, log_fn=lambda *a: None)
        emp = res["models"]["single_ind"]["0"]["regions"]["rk"]["ol_feedback"]["ind_control_empty_pseudo_regions"]
        assert emp["large"]["R2p"]["empty_episode_ratio_frames"] == 6 * 2 * 12 and emp["large"]["R2"]["empty_episode_ratio_frames"] == 0 and emp["small"]["R2"]["total_episode_ratio_frames"] == 6 * 2 * 12
    check("ID-size control: fake-boundary labels on ind use the comparison level's nominal ratio (metrics.region_labels); empty pseudo-regions are counted", t_ctrl_labels_fake)

    def t_pilot():
        res, c2, info = run_world({"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False}, pilot=True)
        assert res["verdicts_main"] is None and res["pilot_verdicts"]["primary"]["H020-a"]["status"] == V.MET and "pilot" in res["verdict_note"]
        res2, _, _ = run_world({"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False}, pilot=False, smoke=True)
        assert res2["verdicts_main"] is None
    check("pilot: true (or smoke) blocks verdicts_main; labels only under pilot_verdicts", t_pilot)

    def t_incomplete():
        res, c2, info = run_world({"gamma12": 0.5, "b_effect": True}, {"gamma12": 0.0, "b_effect": False}, pilot=False, per_level=6)
        c3 = copy.deepcopy(c2)
        c3["eval_episodes_per_level"] = 100
        res = AN.finalize(c3, res, info, False)
        p = res["verdicts_main"]["primary"]
        assert p["H020-a"]["status"] == V.NA and "incomplete" in " ".join(p["H020-a"]["reasons"]) and res["verdicts_main"]["completeness_problems"]
    check("incomplete evaluation set (6 < 100 episodes per level) forces not_evaluable", t_incomplete)

    def t_noise_persist_baselines():
        res = world["res"]
        r = res["models"]["single_ind"]["0"]["regions"]["rk"]
        assert "persistence" in r and "noise" in r and "tf1" in r
        assert res["models"]["single_ind"]["0"]["readouts"]["rd"]["noise"].get("note")                    # RD noise is not decoded
    check("persistence and noise baselines are produced for the patch readouts; RD noise is marked not computed", t_noise_persist_baselines)

    # ---------------------------------------------------------------- toy extraction (real branch VWorldModel class when importable)
    src = paths["acwm_src"]
    try:
        model = toy_model(src)
    except Exception as e:
        log("real VWorldModel not importable (%r): extraction tests are skipped" % (e,))
        model = None

    def t_extract():
        if model is None:
            return "skip"
        from exp018 import evalcore as EC
        c2 = copy.deepcopy(cfg)
        c2["extract"]["batch_episodes"] = 4
        c2["smoke"]["n_cal_episodes"], c2["smoke"]["n_err_episodes"] = 4, 4
        c2["calibration"]["ks"] = [1, 4]
        ctx = StubCtx(c2, model=model, per_level=4)
        ro = toy_readouts(model, ctx, c2)
        st = {"mean": [0.0] * 6, "std": [1.0] * 6}
        arrs, meta = EX.extract_model(model, ctx, st, ro, c2, torch.device("cpu"), tag="toy")
        E = len(ctx.eval_idx)
        assert arrs["area__rk__ol_feedback"].shape == (E, 12) and arrs["score__rk__real"].shape == (E, 13, 196) and arrs["area__rd__real"].shape == (E, 13)
        assert np.all(np.isfinite(arrs["area__rp_all9__noise"])) and np.all(np.isnan(arrs["area__rd__noise"])) and np.all(np.isfinite(arrs["area__rd__ol_feedback"]))
        # open-loop feedback equals a manual rollout; reset differs only through the proprio slot
        ac = EX.make_acts(ctx, ctx.eval_idx[:2], st)
        vt = torch.as_tensor(np.asarray(ctx.tokens[:2]), dtype=torch.float32)
        z_all = EC.build_z(model, vt, ac, torch.zeros(2, 13))
        z = z_all[:, :1]
        for k in range(1, 13):
            zp = model.predict(z[:, -1:])[:, -1:].clone()
            if k == 1:
                first = zp[..., :384].clone()
            if k < 12:
                zp = model.replace_actions_from_z(zp, ac[:, k:k + 1])
            z = zp
        man_err1 = (first - vt[:, 1:2]).norm(dim=-1)[0, 0].numpy()
        assert np.allclose(arrs["err__ol_feedback"][0, 0].astype(np.float32), man_err1, atol=2e-2, rtol=2e-2)
        tf0 = EX.tf1_preds(model, z_all)
        assert torch.allclose(tf0[:, 0], first[:, 0], atol=1e-5), "frame-1 teacher-forced prediction equals the first open-loop step"
        assert np.allclose(arrs["err__tf1"][:, 0], arrs["err__ol_feedback"][:, 0], atol=2e-2)
        # noise baseline: patch-mean error norm matches ol_feedback
        assert np.allclose(arrs["err__noise"].astype(np.float32).mean(-1), arrs["err__ol_feedback"].astype(np.float32).mean(-1), rtol=0.05)
        # real-token readouts do not depend on the mode
        assert np.all(np.isfinite(arrs["score__rp_ind__tf1"].astype(np.float32)))
        assert "cal__A0__rd" in arrs and arrs["cal__A_c2__rk"].shape == arrs["cal__dA_true"].shape and meta["calibration"]["n_items"] == len(arrs["cal__k"])
        assert meta["seconds_main_loop"] > 0 and "timers" in meta
    check("toy extraction: shapes, on-the-fly readouts, open-loop = manual rollout, tf1 first frame = first rollout step, noise norm matched, calibration arrays", t_extract)

    def t_verify_inputs():
        if model is None:
            return "skip"
        c2 = copy.deepcopy(cfg)
        ctx = StubCtx(c2, model=model, per_level=2)
        st = {"mean": [0.0] * 6, "std": [1.0] * 6}
        ac = EX.make_acts(ctx, ctx.eval_idx, st)
        f = EX.verify_inputs(model, ctx, ctx.eval_idx, ac, torch.device("cpu"))
        assert f["encode_vs_cache_relative_error"] < 5e-3
        ctx.tokens = np.asarray(ctx.tokens) * 1.1                                       # cache no longer matches the frames
        try:
            EX.verify_inputs(model, ctx, ctx.eval_idx, ac, torch.device("cpu"))
        except AssertionError:
            return
        raise AssertionError("corrupted cache accepted")
    check("verify_inputs: cached tokens reproduce from frames and build_z == model.encode; a corrupted cache is rejected", t_verify_inputs)

    def t_acts_stats():
        ctx = StubCtx(copy.deepcopy(cfg), model=model, per_level=1) if model is not None else None
        if ctx is None:
            return "skip"
        a = EX.make_acts(ctx, np.array([0, 1]), {"mean": [1.0] * 6, "std": [2.0] * 6})
        assert a.shape == (2, 13, 30) and torch.all(a[:, 12] == 0)
        raw = torch.as_tensor(np.asarray(ctx.actions[0]))
        assert torch.allclose(a[0, 0], ((raw[:5] - 1.0) / 2.0).reshape(-1))
    check("action normalisation/grouping: (E,13,30), last row zeros, first group = 5 normalised raw actions", t_acts_stats)

    # ---------------------------------------------------------------- mini cache, stats, stage glue
    def t_mini():
        d = Path(tempfile.mkdtemp())
        src_dir = d / "remote"
        src_dir.mkdir()
        rows = []
        for part, levels, n in (("train", ["a060", "ind", "a160"], 6), ("test", LEVELS, 6)):
            for l in levels:
                for r in range(n):
                    rows.append({"id": len(rows), "part": part, "level": l, "rank_in_level": r, "name": "e", "split": "s"})
        E = len(rows)
        rng = np.random.RandomState(0)
        tok = rng.randn(E, 13, 196, 384).astype(np.float16) if False else rng.randn(E, 2, 3).astype(np.float16)
        np.save(src_dir / "tokens_dino.npy", tok)
        np.save(src_dir / "frames_u8.npy", rng.randint(0, 255, (E, 2, 3), dtype=np.uint8))
        np.save(src_dir / "mask_feat.npy", rng.rand(E, 13, 3).astype(np.float32))
        np.save(src_dir / "actions_raw.npy", rng.rand(E, 60, 6).astype(np.float32))
        B.write_json(rows, src_dir / "episodes.json")
        B.write_json({"K": 13}, src_dir / "meta.json")

        def fetch(path, off, cnt):
            with open(path, "rb") as f:
                f.seek(off)
                return f.read(cnt)
        c2 = copy.deepcopy(cfg)
        c2["smoke"]["mini_ranks_per_level"], c2["smoke"]["mini_ind_train"] = 2, 3
        sel = PR.build_mini(c2, d / "out", fetch, str(src_dir), lambda p: Path(p).read_text(encoding="utf-8"))
        t_out = np.load(d / "out" / "q1_tokens" / "tokens_dino.npy")
        assert len(sel) == 9 * 2 + 3 and t_out.shape == (len(sel), 2, 3) and np.array_equal(t_out, tok[sel])
        assert np.array_equal(np.load(d / "out" / "q1_tokens" / "mask_feat.npy"), np.load(src_dir / "mask_feat.npy")[sel])
        nr = B.read_json(d / "out" / "q1_tokens" / "episodes.json")
        assert [r["orig_id"] for r in nr] == sel and [r["id"] for r in nr] == list(range(len(sel)))
        assert sum(r["part"] == "train" for r in nr) == 3 and all(r["level"] == "ind" for r in nr if r["part"] == "train")
    def t_mini_local():
        d = Path(tempfile.mkdtemp())
        src_dir = d / "remote"
        src_dir.mkdir()
        rows = []
        for part, levels, n in (("train", ["a060", "ind", "a160"], 6), ("test", LEVELS, 6)):
            for l in levels:
                for r in range(n):
                    rows.append({"id": len(rows), "part": part, "level": l, "rank_in_level": r, "name": "e", "split": "s"})
        E = len(rows)
        rng = np.random.RandomState(0)
        np.save(src_dir / "tokens_dino.npy", rng.randn(E, 2, 3).astype(np.float16))
        np.save(src_dir / "frames_u8.npy", rng.randint(0, 255, (E, 2, 3), dtype=np.uint8))
        np.save(src_dir / "mask_feat.npy", rng.rand(E, 13, 3).astype(np.float32))
        np.save(src_dir / "actions_raw.npy", rng.rand(E, 60, 6).astype(np.float32))
        B.write_json(rows, src_dir / "episodes.json")
        B.write_json({"K": 13}, src_dir / "meta.json")
        c2 = copy.deepcopy(cfg)
        c2["smoke"]["mini_ranks_per_level"], c2["smoke"]["mini_ind_train"] = 2, 3
        before = {f.name: f.stat().st_mtime_ns for f in src_dir.iterdir()}
        def fetch_(p_, o, c):
            with open(p_, "rb") as f:
                f.seek(o)
                return f.read(c)
        sel_a = PR.build_mini(c2, d / "a", fetch_, str(src_dir), lambda p_: Path(p_).read_text(encoding="utf-8"))
        sel_b = PR.build_mini_local(c2, d / "b", src_dir, log_fn=lambda *a: None)
        assert sel_a == sel_b and len(PR.contiguous_runs(sel_b)) < len(sel_b)
        for n in ("tokens_dino", "frames_u8", "mask_feat", "actions_raw"):
            assert (d / "a" / "q1_tokens" / (n + ".npy")).read_bytes() == (d / "b" / "q1_tokens" / (n + ".npy")).read_bytes(), n
        assert B.read_json(d / "a" / "q1_tokens" / "episodes.json") == B.read_json(d / "b" / "q1_tokens" / "episodes.json")
        assert before == {f.name: f.stat().st_mtime_ns for f in src_dir.iterdir()}               # source untouched
        assert PR.contiguous_runs([1, 2, 3, 7, 8, 12]) == [(1, 3), (7, 2), (12, 1)]
    check("mounted-file mini cache (coalesced reads) is byte-identical to the fake-remote one; the source is not modified", t_mini_local)

    check("mini cache by range reads: selected rows are bit-identical to the source rows (offset arithmetic via the npy header)", t_mini)

    def t_stats():
        d = Path(tempfile.mkdtemp())
        acts = [torch.randn(64, 8) for _ in range(3)]
        for sp in ("ind_train", "a060_train", "a160_train"):
            (d / "data" / sp).mkdir(parents=True)
            torch.save([{"video_path": "x/episode_%05d.mp4" % i, "actions": acts[i]} for i in range(3)], d / "data" / sp / "metadata.pt")
        for c in cfg["conditions"]:
            for s in cfg["train_seeds"]:
                rd = d / "man" / B.run_name(cfg, c, s)
                rd.mkdir(parents=True)
                sps = ["ind_train"] if c == "single_ind" else ["a060_train", "ind_train", "a160_train"]
                B.write_json({"episodes": [{"dir": "/elsewhere/" + sp, "name": "episode_%05d.mp4" % i} for sp in sps for i in range(3)]}, rd / "train_manifest.json")
        out = d / "stats.json"
        res = PR.run_stats(cfg, cfg2, d / "man", d / "data", out)
        a = torch.cat([x[:, [0, 1, 2, 4, 5, 6]] for x in acts])
        r = res["exp002_single_ind_s0"]
        assert r["n_train_episodes"] == 3 and np.allclose(r["mean"], a.mean(0).numpy(), atol=1e-6) and np.allclose(r["std"], (a.std(0) + 1e-6).numpy(), atol=1e-6)
        assert len(res) == 6
    check("action statistics of the six runs from their training manifests (mean, unbiased std + 1e-6)", t_stats)

    def t_preflight():
        from . import stages as S

        class A:
            stage, smoke, runs, force = "extract", False, None, False
        p = dict(B.resolve_paths(cfg))
        p["cache002"] = Path(tempfile.mkdtemp())
        un = copy.deepcopy(cfg)
        un["approved"]["gpu_main_extract"] = False                                       # explicit unapproved copy (independent of config.yaml)
        bad = S.preflight(un, cfg2, p, A)
        assert bad and any("tokens_dino" in b for b in bad)
        assert any("approved.gpu_main_extract" in b for b in bad)                       # main extraction needs a human approval
        ap = copy.deepcopy(cfg)
        ap["approved"]["gpu_main_extract"] = True                                        # explicit approved copy: the approval problem disappears, the missing cache is still reported
        bad2 = S.preflight(ap, cfg2, p, A)
        assert any("tokens_dino" in b for b in bad2) and not any("approved.gpu_main_extract" in b for b in bad2)
    check("preflight (exit 4) reports a missing cache and the unapproved main extraction", t_preflight)

    def t_attempts():
        d = Path(tempfile.mkdtemp())
        p = {"results_dir": d}
        c2 = copy.deepcopy(cfg)
        from exp002.common import attempts_record
        for _ in range(3):
            attempts_record(p, "stage:extract", False)
        try:
            B.attempts_check(c2, p, "stage:extract")
        except RuntimeError:
            attempts_record(p, "stage:extract", True)
            assert B.attempts_check(c2, p, "stage:extract") == 0
            return
        raise AssertionError("fourth attempt allowed")
    check("attempts: the fourth consecutive failure is refused (max 3)", t_attempts)

    def t_integration():
        """prep -> extract (toy model, CPU) -> save -> analyze -> smoke_report through the real stage functions on a synthetic cache (needs cv2 and the branch checkout)."""
        try:
            import cv2  # noqa: F401
        except ImportError:
            return "skip"
        if model is None:
            return "skip"
        from exp002.masks import cloth_mask
        from . import stages as S
        root = Path(tempfile.mkdtemp())
        c2 = copy.deepcopy(cfg)
        c2["extract"]["batch_episodes"] = 2
        c2["smoke"]["n_cal_episodes"], c2["smoke"]["n_err_episodes"], c2["smoke"]["bank_patches"] = 1, 4, 3000
        c2["calibration"]["ks"] = [1, 4]
        p = B.resolve_paths(c2, env={"EXP002_CACHE": str(root / "c002"), "EXP020_CACHE": str(root / "c020"), "ACWM_PHYS_SRC": str(paths["acwm_src"])})
        p["exp"], p["results_dir"], p["logs"] = root / "exp", root / "exp" / "results", root / "logs"
        p["exp"].mkdir()
        td = B.tokens_dir(p)
        td.mkdir(parents=True)
        rows = []
        for part, levels, n in (("train", ["ind"], 4), ("test", LEVELS, 4)):
            for l in levels:
                for r in range(n):
                    rows.append({"id": len(rows), "part": part, "level": l, "rank_in_level": r, "name": "episode_%05d.mp4" % r, "split": "%s_%s" % (l, part)})
        E = len(rows)
        frames = np.zeros((E, 13, 224, 224, 3), np.uint8)
        mf = np.zeros((E, 13, 3), np.float32)
        for i, r in enumerate(rows):
            c = block_cov(SIDE[r["level"]]).reshape(14, 14)
            for k in range(13):
                f = np.full((14, 14, 3), 30, np.uint8)
                f[c > 0] = (200, 100, 40)
                f[0, 0, 0] = (k * 7 + i) % 200
                frames[i, k] = np.repeat(np.repeat(f, 16, 0), 16, 1)
                mf[i, k, 0] = cloth_mask(frames[i, k], cfg2["mask"]).sum()
        x = torch.as_tensor(frames).float().permute(0, 1, 4, 2, 3) / 127.5 - 1
        with torch.no_grad():
            tok = model.encoder(x.reshape(-1, 3, 224, 224)).reshape(E, 13, 196, 384).numpy().astype(np.float16)
        np.save(td / "tokens_dino.npy", tok)
        np.save(td / "frames_u8.npy", frames)
        np.save(td / "mask_feat.npy", mf)
        np.save(td / "actions_raw.npy", np.random.RandomState(0).randn(E, 60, 6).astype(np.float32) * 1e-3)
        B.write_json(rows, td / "episodes.json")
        B.write_json({"encoder_fingerprint": "x", "K": 13}, td / "meta.json")
        assert PR.run_prep(c2, cfg2, p, True) == 0
        ctx = EX.Context(c2, cfg2, p, True)
        rp, rk = RO.load_params_npz(ctx.params_path, c2, torch.device("cpu"))
        ro = RO.ReadoutSet(rd=RO.RDReadout(RO.make_decoder_fn(model), lambda rgb: rgb[..., 0] > 100, 16), rp=rp, rk=rk)
        st = {"mean": [0.0] * 6, "std": [1e-3] * 6, "n_train_episodes": 900}
        for cond in c2["conditions"]:
            arrs, meta = EX.extract_model(model, ctx, st, ro, c2, torch.device("cpu"), tag=cond)
            EX.save_extract(p, c2, True, cond, 0, arrs, meta, {"run": B.run_name(c2, cond, 0), "seconds_load_model": 1.0, "gpu": "none"})
        assert AN.run_analyze(c2, cfg2, p, True) == 0
        r = B.read_json(p["exp"] / "results_smoke.json")
        assert r["verdicts_main"] is None and r["pilot_verdicts"]["primary"]["H020-a"]["status"] == V.NA and r["interpretation"] is None

        class A:
            smoke = True
        assert S.run_smoke_report(c2, cfg2, p, A) == 0
        assert (p["results_dir"] / "smoke" / "cost_estimate.json").exists()
    check("stage glue on a synthetic cache: prep -> extract -> analyze -> smoke_report (needs cv2; 4 smoke episodes, verdicts not_evaluable and blocked as pilot)", t_integration)

    def t_driver():
        from . import driver as D
        import zipfile
        c = copy.deepcopy(cfg)
        c["pilot"], c["approved"]["gpu_main_extract"] = True, False                      # explicit unapproved copy (independent of config.yaml)
        assert len(D.flag_problems(c)) == 2
        c["pilot"], c["approved"]["gpu_main_extract"] = False, True                      # explicit approved copy
        assert D.flag_problems(c) == []
        c2 = copy.deepcopy(c)
        c2["pilot"] = False
        c2["approved"]["gpu_main_extract"] = False
        assert any("gpu_main_extract" in b for b in D.flag_problems(c2))
        c3 = copy.deepcopy(c)
        c3["pilot"] = True
        assert any("pilot" in b for b in D.flag_problems(c3))
        c4 = copy.deepcopy(c)
        c4["criteria"]["c3_tol"] = 0.2
        assert any("criteria" in b for b in D.flag_problems(c4))                          # approved thresholds are guarded
        assert D.run_names(cfg) == ["exp002_single_ind_s0", "exp002_single_ind_s1", "exp002_single_ind_s2", "exp002_multi_60_ind_160_s0", "exp002_multi_60_ind_160_s1", "exp002_multi_60_ind_160_s2"]
        d = Path(tempfile.mkdtemp())
        (d / "s").mkdir()
        (d / "t").mkdir()
        (d / "s" / "a.bin").write_bytes(b"x" * 100)
        (d / "s" / "b.bin").write_bytes(b"y" * 50)
        (d / "t" / "a.bin").write_bytes(b"x" * 100)                                         # present with the same size -> skipped
        (d / "t" / "b.bin").write_bytes(b"y" * 10)                                          # truncated -> copied again
        plan = D.copy_plan(d / "s", d / "t", ["a.bin", "b.bin", "c.bin"] if False else ["a.bin", "b.bin"])
        assert [Path(p[1]).name for p in plan] == ["b.bin"] and plan[0][2] == 50
        assert D.disk_ok(1000, 800) and not D.disk_ok(900, 800)
        # extraction validity: valid pair kept, partial removed
        npz, js = d / "m.npz", d / "m.json"
        np.savez_compressed(npz, eval_idx=np.arange(3))
        assert not D.extract_valid(npz, js) and D.clean_partial(npz, js) and not npz.exists()      # npz without json = interrupted before the meta was written
        np.savez_compressed(npz, eval_idx=np.arange(3))
        js.write_text("{}")
        assert D.extract_valid(npz, js) and not D.clean_partial(npz, js) and npz.exists()
        npz.write_bytes(npz.read_bytes()[:40])                                              # truncated archive
        assert not D.extract_valid(npz, js) and D.clean_partial(npz, js) and not js.exists()
        np.savez_compressed(npz, other=np.arange(2))
        js.write_text("{}")
        assert not D.extract_valid(npz, js)                                                 # archive without eval_idx
        assert D.pack_members(["a/results.json", "b/model_latest.pth", "c/tokens_dino.npy", "c/frames_u8.npy", "d/x.npz"]) == ["a/results.json", "d/x.npz"]
        assert len(D.sha256(npz)) == 64
    check("main-run driver helpers: refusal without pilot false / approval / unchanged criteria, resume copy plan, disk check, partial-extraction detection and cleanup, pack filter", t_driver)

    log("selftest: passed=%d failed=%d skipped=%d" % (len(PASS), len(FAIL), len(SKIP)))
    for n in SKIP:
        log("  SKIPPED %s" % n)
    for n, e in FAIL:
        log("  FAILED %s: %s" % (n, e))
    return 0 if not FAIL else 1
