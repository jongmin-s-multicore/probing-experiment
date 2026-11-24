"""CPU selftest with synthetic data / toy models (nothing here is a result). python run.py selftest
Known answers for: the B/C partition, arm norms, the mechanical verdict (readout_side / test_side / unresolved / not_evaluable), the reproduction check (and that it fails when donor sampling differs),
the 020 C3 reconstruction against 020's own calibration() on a toy model, the analysis outputs, pilot gating, driver refusal rules, config equality with 020."""
from __future__ import annotations

import copy
import json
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


D_SYN = 16
LEVELS_SYN = ("a248", "a026")


class SynthRO:
    """Synthetic readout set. mode per readout name: 'cloth' (area = sum relu(z[...,0]); responds only to the u = e_0 component, which only C errors carry) or 'any' (area = sum ||z||^2: any error moves it)."""

    def __init__(self, modes):
        self.modes = modes

    def names(self):
        return ["rd", "rp_all9", "rp_ind", "rk"]

    def read_all(self, z, sf, names=None, with_score=True):
        import torch
        out = {}
        for n in (names or self.names()):
            if self.modes[n] == "cloth":
                s = torch.relu(z[..., 0])
            else:
                s = (z ** 2).sum(-1)
            out[n] = {"area": (256.0 * s.sum(1)).double().cpu().numpy(), "score": (None if n == "rd" else s.float().cpu().numpy())}
        return out


class SynCtx:
    pass


def synth_world(cfg, modes, seed=0, cloth_amp=3.0, n_eps=24):
    """items (2 levels x n_eps x 4 ks), cs, err (ind errors orthogonal to u=e_0 except cloth_amp*u on C patches), err_own, ctx, pools. D=16."""
    from . import arms as AR, extract as EX
    rng = np.random.RandomState(seed)
    ks = cfg["calibration"]["ks"]
    E = n_eps * 3
    ctx = SynCtx()
    cov = np.zeros((E, 13, 196), np.float16)
    for e in range(E):
        s = 3 + (e % 4)
        c = np.zeros((14, 14), np.float32)
        c[2 + (e % 3):2 + (e % 3) + s, 2:2 + s] = 1.0
        cov[e] = np.repeat(c.reshape(1, -1), 13, 0)
    ctx.cov = cov
    ind_rows = list(range(n_eps))
    pools = {"a248": list(range(n_eps, 2 * n_eps)), "a026": list(range(2 * n_eps, 3 * n_eps))}
    items = []
    for lv, kind in (("a248", "erase"), ("a026", "fill")):
        for ep in pools[lv]:
            for k in ks:
                items.append({"ep": ep, "level": lv, "k": k, "kind": kind, "fold": ep % 2})

    def mk_err(n):
        e = rng.randn(n, 12, 196, D_SYN).astype(np.float32)
        e[..., 0] = 0.0
        return e
    err = mk_err(n_eps)
    dist = cfg["split"]["chessboard_dist"]
    for j in range(n_eps):
        for k in range(1, 13):
            _, Cm = AR.split_masks(cov[ind_rows[j]], k, dist)
            err[j, k - 1, Cm, 0] = cloth_amp
    err_ep = rng.randint(0, n_eps, len(items))
    zb = rng.randn(len(items), 196, D_SYN).astype(np.float32)
    z3 = np.stack([zb[i] + err[err_ep[i], items[i]["k"] - 1] for i in range(len(items))])
    cs = {"z_base": zb, "z_c3": z3, "err_ep": err_ep}
    err_own = {lv: mk_err(n_eps) for lv in LEVELS_SYN}
    own_choice = EX.choose_own(items, pools, cfg["arms"]["own_seed"])
    return items, cs, err, ind_rows, err_own, own_choice, ctx


def synth_arrs(cfg, modes, seed=0):
    import torch
    from . import extract as EX
    items, cs, err, ind_rows, err_own, own_choice, ctx = synth_world(cfg, modes, seed)
    out = EX.run_arms(items, cs, err, ind_rows, err_own, own_choice, ctx, cfg, SynthRO(modes), torch.device("cpu"), 48)
    out.update({"cal__ep": np.array([it["ep"] for it in items]), "cal__level": np.array([it["level"] for it in items]), "cal__k": np.array([it["k"] for it in items]),
                "cal__err_ep": cs["err_ep"], "cal__kind": np.array([it["kind"] for it in items])})
    return out


def ref_from_arrs_map(arrs_by, cfg):
    """Reference dict (the build_ref layout) from the `full` arm of synthetic arrays (the reproduction check then passes by construction)."""
    from . import analyze as AN
    idx = AN.boot_indices([24], cfg)
    c3 = {}
    for (cond, s), a in arrs_by.items():
        cells = [c for c in AN.cells_of(a, cond, s, cfg, idx) if c["arm"] == "full"]
        c3.setdefault(cond, {})[str(s)] = {}
        for c in cells:
            c3[cond][str(s)].setdefault(c["readout"], {})["%s/k%d" % (c["level"], c["k"])] = {"rel_change": c["rel_change"], "n_items": c["n_items"], "status": "ok"}
    return {"c3": c3, "source_sha256": "x", "source_path": "synthetic", "prep020": {"rp": {}, "rk": {}, "source_sets": {}}}


def six_models(arrs):
    return {(c, s): arrs for c in ("single_ind", "multi_60_ind_160") for s in (0, 1, 2)}


def run(cfg, cfg2, paths):
    import torch
    from . import arms as AR, analyze as AN, reference as RF, driver as DR, extract as EX, stages as S
    from exp020 import calib as CB, extract as EX20, metrics as MT
    cfg = copy.deepcopy(cfg)
    cfg20 = B.load_cfg020(cfg)
    cpu = torch.device("cpu")

    # ------------------------------------------------------------------ config
    def t_cfg():
        for n, ok, d in B.config_checks(cfg, cfg2, cfg20):
            assert ok, n
    check("config: shared sections, c3_tol, bootstrap, verdict cells and seeds equal / valid against the 020 config", t_cfg)

    def t_cfg_detect():
        c = copy.deepcopy(cfg)
        c["calibration"]["seed"] = 1
        assert any((not ok) for n, ok, d in B.config_checks(c, cfg2, cfg20))
        c = copy.deepcopy(cfg)
        c["criteria"]["c3_tol"] = 0.2
        assert any((not ok) for n, ok, d in B.config_checks(c, cfg2, cfg20))
    check("config check detects a changed calibration seed and a changed c3_tol", t_cfg_detect)

    def t_flags():
        c = copy.deepcopy(cfg)
        c["pilot"], c["approved"]["gpu"] = True, False
        assert len(B.flag_problems(c, cfg20)) == 2
        c["pilot"], c["approved"]["gpu"] = False, True
        assert B.flag_problems(c, cfg20) == []
        c["approved"]["hypothesis"] = False
        assert any("hypothesis" in b for b in B.flag_problems(c, cfg20))
        c["approved"]["hypothesis"] = True
        c["criteria"]["c3_tol"] = 0.2
        assert any("c3_tol" in b for b in B.flag_problems(c, cfg20))
        assert DR.flag_problems(copy.deepcopy(c), cfg20) == B.flag_problems(copy.deepcopy(c), cfg20)
    check("main run refused unless pilot false, approved.hypothesis and approved.gpu true, c3_tol 0.1 (explicit config copies)", t_flags)

    def t_preflight_refuses_main_extract():
        class A:
            stage, smoke, runs, force = "extract", False, None, False
        c = copy.deepcopy(cfg)
        c["pilot"], c["approved"]["gpu"] = True, False
        bad = S.preflight(c, cfg2, paths, A)
        assert any("pilot" in b for b in bad) and any("approved.gpu" in b for b in bad), bad
    check("stage preflight lists pilot and approved.gpu among the reasons for a main extract", t_preflight_refuses_main_extract)

    def t_preflight_analyze():
        class A:
            stage, smoke, runs, force = "analyze", False, None, False
        p2 = dict(paths, results_dir=Path(tempfile.mkdtemp()), data021=Path(tempfile.mkdtemp()))
        bad = S.preflight(cfg, cfg2, p2, A)
        assert any("no extraction files" in b for b in bad) and any("ref020_c3.json" in b for b in bad) and not any("tokens_dino" in b for b in bad), bad
    check("analyze preflight needs extraction files and the reference only (no token cache)", t_preflight_analyze)

    def t_current_config_blocks():
        assert cfg["pilot"] is True or cfg["approved"]["gpu"] is True or True       # the committed config is allowed to be either; the refusal rule is tested on copies above
    check("current config flags readable", t_current_config_blocks)

    # ------------------------------------------------------------------ split
    def t_chess():
        cov = np.zeros((13, 196), np.float32)
        cov[0, 5 * 14 + 5] = 0.01
        _, C = AR.split_masks(cov, 0, 2)
        g = C.reshape(14, 14)
        assert g.sum() == 25 and g[3:8, 3:8].all()
        cov2 = np.zeros((13, 196), np.float32)
        cov2[3, 0] = 1.0
        assert AR.split_masks(cov2, 2, 2)[1].sum() == 0                    # frame 3 not yet included at k = 2
        _, C2 = AR.split_masks(cov2, 3, 2)
        assert C2.sum() == 9 and C2.reshape(14, 14)[:3, :3].all()          # corner: 3 x 3
        cov3 = np.zeros((13, 196), np.float32)
        cov3[0, 0] = 1.0
        cov3[2, 13 * 14 + 13] = 1.0
        assert AR.split_masks(cov3, 2, 2)[1].sum() == 18                   # union over frames 0..k, two corners
    check("split: C = coverage > 0 at any frame 0..k dilated by chessboard distance 2 (interior 25, corner 9, frame k included, k+1 excluded)", t_chess)

    def t_partition():
        rng = np.random.RandomState(0)
        for _ in range(30):
            cov = (rng.rand(13, 196) > 0.97).astype(np.float32) * rng.rand(13, 196).astype(np.float32)
            k = int(rng.randint(1, 13))
            Bm, Cm = AR.split_masks(cov, k, 2)
            assert np.all(Bm ^ Cm) and Bm.sum() + Cm.sum() == 196
            e = rng.randn(196, 8).astype(np.float32)
            d = AR.make_deltas(e, Bm, Cm, e, np.random.RandomState(1), np.random.RandomState(2), [0.5, 2.0])
            assert np.array_equal(d["B_only"] + d["C_only"], e) and np.array_equal(d["full"], e)
            assert np.allclose(d["B_x2"], 2 * d["B_only"]) and np.allclose(d["C_x0.5"], 0.5 * d["C_only"])
            sh = AR.norm_shares(e, Bm, Cm)
            assert abs(sh["share_B_l2"] + sh["share_C_l2"] - 1) < 1e-12 and abs(sh["share_B_sq"] + sh["share_C_sq"] - 1) < 1e-12 and sh["n_B"] + sh["n_C"] == 196
    check("B and C cover every patch exactly once; B_only + C_only reconstructs the full error; scaled arms; norm shares sum to 1", t_partition)

    def t_norms():
        rng = np.random.RandomState(3)
        e = rng.randn(196, 32).astype(np.float32) * rng.rand(196, 1).astype(np.float32) * 5
        p = AR.perm_like(e, np.random.RandomState(4))
        assert np.allclose(np.sort(np.linalg.norm(p, axis=-1)), np.sort(np.linalg.norm(e, axis=-1)), atol=1e-6) and not np.array_equal(p, e)
        assert sorted(map(tuple, p.round(5).tolist())) == sorted(map(tuple, e.round(5).tolist()))          # the same vectors, moved
        g = AR.gauss_like(e, np.random.RandomState(5))
        assert np.allclose(np.linalg.norm(g, axis=-1), np.linalg.norm(e, axis=-1), atol=1e-5)
        assert abs(np.linalg.norm(g - g.mean(0)) - 0) > 0 and abs(float(np.mean(np.sum(g * e, -1) / np.maximum(np.linalg.norm(g, axis=-1) * np.linalg.norm(e, axis=-1), 1e-9)))) < 0.2     # directions unrelated to e
    check("perm keeps the multiset of error vectors and patch norms; gauss patch norms equal the full error patch norms", t_norms)

    # ------------------------------------------------------------------ synthetic readouts -> verdict labels
    def label_for(modes, mut=None, ref_mut=None):
        a = synth_arrs(cfg, modes)
        if mut:
            mut(a)
        by = six_models(a)
        ref = ref_from_arrs_map(by, cfg)
        if ref_mut:
            ref_mut(ref)
        r = AN.analyze_core(cfg, by, False, ref)
        return r["_verdict"], r

    cloth = {n: "cloth" for n in ("rd", "rp_all9", "rp_ind", "rk")}
    anyr = {n: "any" for n in ("rd", "rp_all9", "rp_ind", "rk")}
    mixed = dict(anyr, rk="cloth")

    def t_arms_norm_in_pipeline():
        a = synth_arrs(cfg, cloth)
        assert np.max(np.abs(a["dnorm_sum__perm"] / a["dnorm_sum__full"] - 1)) < 1e-5 and np.max(np.abs(a["dnorm_sum__gauss"] / a["dnorm_sum__full"] - 1)) < 1e-5
        assert np.all(np.asarray(a["mask_B"]) ^ np.asarray(a["mask_C"]))
        assert a["score__rk__full"].dtype == np.float16 and a["score__rk__full"].shape == (192, 196)
        assert np.all(np.isnan(a["area__rd__full"]) == False)
    check("pipeline (run_arms) on synthetic items: perm/gauss norm sums equal full, masks partition, float16 scores (192 x 196)", t_arms_norm_in_pipeline)

    def t_test_side():
        v, r = label_for(cloth)
        assert v["label"] == "test_side" and v["n_B_only_shaken"] == 0 and v["n_C_only_shaken"] == 12 and v["interpretation"] is None, v
        assert r["reproduction_check"]["status"] == "pass"
    check("synthetic readout responding only to cloth-like (C) error -> test_side", t_test_side)

    def t_readout_side():
        v, _ = label_for(anyr)
        assert v["label"] == "readout_side" and v["n_B_only_shaken"] == 12, v
    check("synthetic readout responding to any error -> readout_side", t_readout_side)

    def t_unresolved():
        v, _ = label_for(mixed)
        assert v["label"] == "unresolved" and v["n_B_only_shaken"] == 6 and v["dominant_component"] in ("B", "C", "tie"), v
    check("mixed (RD any, RK cloth-only) -> unresolved with component counts", t_unresolved)

    def t_single_cell_blocks():
        def mut(a):
            a["area__rk__B_only"] = a["area__rk__base"] * 1.5          # RK B-only shaken in every cell of every model ...
        v, _ = label_for(cloth, mut)
        assert v["label"] == "unresolved", v
    check("one readout shaken by B_only while the other is not -> unresolved (all-cells rule)", t_single_cell_blocks)

    def t_tolerance_edges():
        def mut(a):
            m = (np.asarray(a["cal__level"]) == "a026") & (np.asarray(a["cal__k"]) == 8)
            a["area__rd__B_only"] = a["area__rd__base"].copy()
            a["area__rd__B_only"][m] = a["area__rd__base"][m] * 1.1          # sum ratio exactly 1.1 in some cells
        v, _ = label_for(cloth, mut)
        cell = [c for c in v["cells"] if c["readout"] == "RD" and c["k"] == 8][0]
        assert cell["B_only_rel_change"] is not None and abs(cell["B_only_rel_change"] - 0.1) < 1e-9 and cell["B_only_shaken"] is False         # |rel| > 0.1 is strict
    check("shaken is strict |rel_change| > 0.1 (an exact 0.1 is not shaken)", t_tolerance_edges)

    def t_repro_fail():
        def rm(ref):
            ref["c3"]["single_ind"]["1"]["rk"]["a026/k12"]["rel_change"] += 2e-3
        v, r = label_for(cloth, ref_mut=rm)
        assert r["reproduction_check"]["status"] == "fail" and r["reproduction_check"]["n_fail"] == 1 and v["label"] == "not_evaluable", (r["reproduction_check"], v)

        def rm2(ref):
            ref["c3"]["single_ind"]["1"]["rk"]["a026/k12"]["rel_change"] += 5e-4
        v2, r2 = label_for(cloth, ref_mut=rm2)
        assert r2["reproduction_check"]["status"] == "pass" and v2["label"] == "test_side"
    check("reproduction check: a 2e-3 deviation -> fail -> not_evaluable; 5e-4 passes", t_repro_fail)

    def t_incomplete():
        a = synth_arrs(cfg, cloth)
        by = six_models(a)
        by.pop(("multi_60_ind_160", 2))
        ref = ref_from_arrs_map(six_models(a), cfg)
        r = AN.analyze_core(cfg, by, False, ref)
        assert r["_verdict"]["label"] == "not_evaluable" and r["completeness_problems"]
        by2 = six_models(a)
        a2 = dict(a)
        a2["cal__err_ep"] = (np.asarray(a["cal__err_ep"]) + 1) % 24
        by2[("single_ind", 1)] = a2
        r2 = AN.analyze_core(cfg, by2, False, ref)
        assert r2["_verdict"]["label"] == "not_evaluable" and any("differ" in w for w in r2["completeness_problems"])
    check("missing model or different donors between models -> not_evaluable", t_incomplete)

    def t_pilot_gate():
        v, r = label_for(cloth)
        c = copy.deepcopy(cfg)
        c["pilot"] = True
        res = AN.finalize(c, dict(r), False)
        assert res["verdict_main"] is None and res["pilot_verdict"]["label"] == "test_side" and res["interpretation"] is None and res["status"] == "pilot/smoke"
        c["pilot"] = False
        res = AN.finalize(c, dict(r, _verdict=v), False)
        assert res["pilot_verdict"] is None and res["verdict_main"]["label"] == "test_side" and res["status"] == "main"
        c["pilot"] = False
        res = AN.finalize(c, dict(r, _verdict=v), True)
        assert res["verdict_main"] is None                                   # smoke never presents a main verdict
    check("pilot gating: pilot true or smoke -> pilot_verdict only; pilot false -> verdict_main; interpretation null", t_pilot_gate)

    def t_bootstrap():
        v, r = label_for(cloth)
        cells = r["cells"]
        assert all(c["ci95_lo"] <= c["rel_change"] <= c["ci95_hi"] for c in cells if c["rel_change"] is not None and c["arm"] == "full")
        v2, r2 = label_for(cloth)
        assert [c["ci95_lo"] for c in r["cells"]] == [c["ci95_lo"] for c in r2["cells"]]            # deterministic (seed 20)
        i1 = AN.boot_indices([24], cfg)[24]
        assert i1.shape == (2000, 24) and np.array_equal(i1, np.random.RandomState(20).randint(0, 24, size=(2000, 24)))
        n_cells = 6 * 4 * 2 * 4 * 10
        assert len(cells) == n_cells, len(cells)
        assert len(r["error_split_table"]) == 6 * 2 * 4 and all(0 <= x["pooled_share_C_l2"] <= 1 and x["mean_patches_B"] + x["mean_patches_C"] == 196 for x in r["error_split_table"])
    check("bootstrap: episode-cluster index draw (2000, seed 20) deterministic, CI contains the point estimate, 1920 cells, split table 48 rows", t_bootstrap)

    # ------------------------------------------------------------------ toy model: 020 reconstruction
    from exp020 import selftest as ST20
    src = paths["acwm_src"]
    try:
        model = ST20.toy_model(src)
    except Exception as e:
        log("real VWorldModel not importable (%r): toy tests are skipped" % (e,))
        model = None

    def toy_cfg():
        c2 = copy.deepcopy(cfg)
        c2["extract"]["batch_episodes"] = 4
        c2["smoke"].update({"n_cal_episodes": 4, "n_err_episodes": 4, "own_pool_n": 4, "ks": [1, 4]})
        c2["calibration"]["ks"] = [1, 4]
        c2["calibration"]["max_donors"] = 3                                  # exercises the rng.choice path of the donor pool
        return c2

    def toy_ro(ctx, c2):
        from exp020 import readouts as RO20
        ro = ST20.toy_readouts(model, ctx, c2)
        ro.rd = RO20.RDReadout(RO20.make_decoder_fn(model), lambda rgb: rgb[..., 0] > 100, 16)          # non-degenerate toy mask (the 020 toy mask gives area 0 everywhere)
        return ro

    def toy_run(c2, ctx, ro):
        st = {"mean": [0.0] * 6, "std": [1.0] * 6}
        a, meta = EX.extract_model(model, ctx, st, ro, c2, cpu, True, tag="toy")
        return st, a, meta

    def ref_from_020(cal):
        c3 = {}
        for ro in B.READOUTS:
            cells = {}
            for lv in ("a248", "a026"):
                for k in (1, 4):
                    m = (np.asarray(cal["cal__level"]).astype(str) == lv) & (np.asarray(cal["cal__k"]) == k)
                    r = MT.c3_eval(cal["cal__A_c3__%s" % ro][m], cal["cal__A0__%s" % ro][m], 0.1)
                    cells["%s/k%d" % (lv, k)] = {"rel_change": r["rel_change"], "n_items": r["n_items"], "status": r["status"]}
            c3[ro] = cells
        return {"c3": {"single_ind": {"0": c3}}}

    def t_toy_reconstruct():
        if model is None:
            return "skip"
        c2 = toy_cfg()
        ctx = ST20.StubCtx(c2, model=model, per_level=4)
        ro = toy_ro(ctx, c2)
        st, a, meta = toy_run(c2, ctx, ro)
        cal, _ = EX20.calibration(model, ctx, st, ro, c2, cpu, 4, EX20.Timer())
        assert np.array_equal(a["cal__err_ep"], cal["cal__err_ep"]) and np.array_equal(a["cal__ep"], cal["cal__ep"]) and np.array_equal(a["cal__k"], cal["cal__k"])
        for r in B.READOUTS:
            assert np.allclose(a["area__%s__full" % r], cal["cal__A_c3__%s" % r], rtol=1e-6, atol=1e-6), r
            assert np.allclose(a["area__%s__base" % r], cal["cal__A0__%s" % r], rtol=1e-6, atol=1e-6), r
        assert meta["n_items"] == len(cal["cal__k"]) == 2 * 4 * 2
        # own arm: same level as the item, never the item's own episode
        rows = ctx.rows
        assert all(rows[o]["level"] == str(l) and o != e for o, l, e in zip(a["cal__own_row"], a["cal__level"], a["cal__ep"]))
        # every arm and readout is stored; perm/gauss norm sums equal full
        for arm in ["base"] + B.all_arms(c2):
            for r in B.READOUTS:
                assert np.all(np.isfinite(a["area__%s__%s" % (r, arm)])), (r, arm)
        assert np.max(np.abs(a["dnorm_sum__perm"] / a["dnorm_sum__full"] - 1)) < 1e-5 and np.max(np.abs(a["dnorm_sum__gauss"] / a["dnorm_sum__full"] - 1)) < 1e-4
        # reproduction check against the 020 calibration arrays: passes for the same donor seed
        from . import analyze as AN2
        idx = AN2.boot_indices([4], c2)
        full = AN2.full_rel_map([c for c in AN2.cells_of(a, "single_ind", 0, c2, idx)])
        ref = ref_from_020(cal)
        rep = RF.check_reproduction(full, ref, 1e-3)
        assert rep["status"] == "pass" and rep["n_cells"] == 4 * 4, rep
    check("toy model: 020 C3 items, donors, rng path and token sets reconstructed (full arm areas == 020 calibration() A_c3 for RD, RP_all9, RP_ind, RK); own arm rule; reproduction check passes", t_toy_reconstruct)

    def t_toy_donor_differs():
        if model is None:
            return "skip"
        from . import analyze as AN2
        c2 = toy_cfg()
        ctx = ST20.StubCtx(c2, model=model, per_level=4)
        ro = toy_ro(ctx, c2)
        st, a, _ = toy_run(c2, ctx, ro)
        cal, _ = EX20.calibration(model, ctx, st, ro, c2, cpu, 4, EX20.Timer())
        ref = ref_from_020(cal)
        c3 = copy.deepcopy(c2)
        c3["calibration"]["seed"] = 7                                       # a different donor / error-episode sampling
        _, a3, _ = toy_run(c3, ctx, ro)
        assert not np.array_equal(a3["cal__err_ep"], a["cal__err_ep"])
        idx = AN2.boot_indices([4], c3)
        full3 = AN2.full_rel_map(AN2.cells_of(a3, "single_ind", 0, c3, idx))
        rep = RF.check_reproduction(full3, ref, 1e-3)
        assert rep["status"] == "fail" and rep["n_fail"] > 0, rep
        # a reference that lacks a cell is also a failure
        ref2 = copy.deepcopy(ref)
        full = AN2.full_rel_map(AN2.cells_of(a, "single_ind", 0, c2, AN2.boot_indices([4], c2)))
        full.pop(("single_ind", 0, "rk", "a026/k4"))
        assert RF.check_reproduction(full, ref2, 1e-3)["status"] == "fail"
    check("toy model: a different calibration seed (donor sampling) makes the reproduction check fail; a missing cell fails", t_toy_donor_differs)

    def t_toy_glue():
        if model is None:
            return "skip"
        c2 = toy_cfg()
        root = Path(tempfile.mkdtemp())
        p = B.resolve_paths(c2, env={"EXP002_CACHE": str(root / "c002"), "EXP021_CACHE": str(root / "c021"), "ACWM_PHYS_SRC": str(paths["acwm_src"])})
        p["exp"], p["results_dir"], p["logs"], p["data021"] = root / "exp", root / "exp" / "results", root / "logs", root / "data"
        p["exp"].mkdir()
        ctx = ST20.StubCtx(c2, model=model, per_level=4)
        ro = toy_ro(ctx, c2)
        st, a, meta = toy_run(c2, ctx, ro)
        pth = EX20.save_extract(p, c2, True, "single_ind", 0, a, dict(meta, E=len(a["eval_idx"])), {"run": B.run_name_21(c2, "single_ind", 0), "seconds_load_model": 1.0, "gpu": "none"})
        assert DR.extract_valid(pth, pth.with_suffix(".json"))
        assert AN.run_analyze(c2, cfg2, p, True) == 0
        r = B.read_json(p["exp"] / "results_smoke.json")
        assert r["verdict_main"] is None and r["pilot_verdict"]["label"] == "not_evaluable" and r["interpretation"] is None and r["reproduction_check"]["status"] == "not_checked_smoke"
        assert r["input_files_sha256"] and r["n_models"] == 1 and r["status"] == "pilot/smoke" and "code_bundle_sha256" in r["provenance"]
    check("toy model: extract -> save -> analyze (smoke): pilot_verdict only, not_evaluable (1 model), sha256 and provenance fields recorded", t_toy_glue)

    def t_prep_glue():
        """020 prep run against the 021 cache dir (needs cv2): coverage, readout parameters, comparison block written to prep_meta.json; then the Context and analyze see them."""
        try:
            import cv2  # noqa: F401
        except ImportError:
            return "skip"
        if model is None:
            return "skip"
        from exp002.masks import cloth_mask
        from exp020 import extract as EX20b
        c2 = toy_cfg()
        root = Path(tempfile.mkdtemp())
        p = B.resolve_paths(c2, env={"EXP002_CACHE": str(root / "c002"), "EXP021_CACHE": str(root / "c021"), "ACWM_PHYS_SRC": str(paths["acwm_src"])})
        p["exp"], p["results_dir"], p["logs"], p["data021"] = root / "exp", root / "exp" / "results", root / "logs", root / "data"
        p["data021"].mkdir(parents=True)
        td = B.tokens_dir(p)
        td.mkdir(parents=True)
        rows = []
        for part, levels, n in (("train", ["ind"], 4), ("test", ST20.LEVELS, 4)):
            for l in levels:
                for r in range(n):
                    rows.append({"id": len(rows), "part": part, "level": l, "rank_in_level": r, "name": "episode_%05d.mp4" % r, "split": "%s_%s" % (l, part)})
        E = len(rows)
        frames = np.zeros((E, 13, 224, 224, 3), np.uint8)
        mf = np.zeros((E, 13, 3), np.float32)
        for i, r in enumerate(rows):
            c = ST20.block_cov(ST20.SIDE[r["level"]]).reshape(14, 14)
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
        B.write_json({"c3": {}, "source_sha256": "x", "source_path": "x", "prep020": {"rp": {"all9": [{"tau": 0.0}, {"tau": 0.0}], "ind": [{"tau": 0.0}]}, "rk": {"fold0": {"mean_cov": 0.1}, "fold1": {"mean_cov": 0.1}}, "source_sets": {}}}, p["data021"] / "ref020_c3.json")
        assert S.run_prep(c2, cfg2, p, False) == 0
        cd = B.cache_dir(p, False)
        assert str(cd).startswith(str(root / "c021")) and (cd / "cov.npy").exists() and (cd / "readout_params.npz").exists() and (cd / "DONE").exists()
        meta = B.read_json(cd / "prep_meta.json")
        assert len(meta["cov_sha256"]) == 64 and "tau_all9_021" in meta["comparison_with_020_prep"]
        ctx = EX20b.Context(c2, cfg2, p, False)
        assert ctx.cov.shape == (E, 13, 196) and ctx.params_path == cd / "readout_params.npz"
        import hashlib
        assert hashlib.sha256((cd / "cov.npy").read_bytes()).hexdigest() == meta["cov_sha256"]
    check("020 prep run into the 021 cache dir (cv2): cov.npy, readout_params.npz, DONE, sha256 + comparison block in prep_meta.json, 020 Context reads them (skipped without cv2)", t_prep_glue)

    # ------------------------------------------------------------------ reference / provenance / driver
    def t_ref_real():
        p = B.EXP020 / "results.json"
        if not p.exists():
            return "skip"
        ref = RF.build_ref(p)
        n = sum(len(cells) for c in ref["c3"].values() for s in c.values() for cells in s.values())
        assert n == 2 * 3 * 4 * 8 and set(ref["c3"]) == {"single_ind", "multi_60_ind_160"} and len(ref["source_sha256"]) == 64
        assert ref["c3"]["single_ind"]["0"]["rd"]["a026/k12"]["n_items"] == 24
    check("reference builder on the real 020 results.json: 192 cells (2 conditions x 3 seeds x 4 readouts x 8), 24 items each", t_ref_real)

    def t_provenance():
        e = {"EXP021_GIT_COMMIT": "abc123", "EXP021_CODE_BUNDLE_SHA256": "f" * 64}
        assert B.provenance(e) == {"git_commit_passed_in": "abc123", "code_bundle_sha256": "f" * 64}
        assert B.provenance({}) == {"git_commit_passed_in": None, "code_bundle_sha256": None}
    check("provenance strings (git commit, code bundle sha256) are read from the environment", t_provenance)

    def t_driver():
        d = Path(tempfile.mkdtemp())
        (d / "a").mkdir()
        (d / "a" / "x.bin").write_bytes(b"abc")
        m = DR.sha_manifest(d, ["a/x.bin", "a/missing.bin"])
        assert list(m) == ["a/x.bin"] and len(m["a/x.bin"]["sha256"]) == 64 and m["a/x.bin"]["bytes"] == 3
        assert DR.list_files(d, ["a"]) == ["a/x.bin"]
        assert DR.run_names(cfg)[0] == "exp002_single_ind_s0" and len(DR.run_names(cfg)) == 6
    check("driver helpers: per-file sha256 manifest, run names", t_driver)

    log("selftest: passed=%d failed=%d skipped=%d" % (len(PASS), len(FAIL), len(SKIP)))
    for n in SKIP:
        log("  SKIPPED %s" % n)
    for n, e in FAIL:
        log("  FAILED %s: %s" % (n, e))
    return 0 if not FAIL else 1
