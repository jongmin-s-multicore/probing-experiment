"""CPU selftest with toy models and synthetic data (NOT results). Known answers, planted signals, and failure cases of the four checks."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, MODES, NODES

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("  [%s] %s %s" % ("ok" if cond else "FAIL", name, detail), flush=True)


NV, NP, NA, PT, LB = 8, 2, 3, 16, 6          # toy visual dims, proprio dims, action dims, patches (4x4), blocks


def toy_classes():
    import torch
    nn = torch.nn
    D = NV + NP + NA

    class Lin(nn.Module):
        def __init__(self, s):
            super().__init__()
            self.l = nn.Linear(D, D, bias=False)
            nn.init.normal_(self.l.weight, std=s)

        def forward(self, x):
            return self.l(x)

    class Tr(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.ModuleList([Lin(0.25), Lin(0.25)]) for _ in range(LB)])
            self.norm = nn.LayerNorm(D)

        def forward(self, x):
            for attn, ff in self.layers:
                x = attn(x) + x
                x = ff(x) + x
            return self.norm(x)

    class Pred(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_embedding = nn.Parameter(torch.randn(1, PT, D) * 0.1)
            self.dropout = nn.Dropout(0.0)
            self.transformer = Tr()

        def forward(self, x):
            x = x + self.pos_embedding[:, :x.shape[1]]
            return self.transformer(self.dropout(x))

    class World(nn.Module):
        def __init__(self):
            super().__init__()
            self.predictor = Pred()
            self.R = nn.Parameter(torch.randn(12, NV) * 0.5, requires_grad=False)
            self.A = nn.Parameter(torch.randn(30, NA) * 0.5, requires_grad=False)
            self.pb = nn.Parameter(torch.randn(NP), requires_grad=False)
            self.proprio_dim, self.action_dim = NP, NA

        def encode(self, obs, act):
            v = obs["visual"]
            Bn, K = v.shape[:2]
            pt = v.reshape(Bn, K, 3, 4, 2, 4, 2).permute(0, 1, 3, 5, 2, 4, 6).reshape(Bn, K, PT, 12)
            zv = pt @ self.R
            zp = (obs["proprio"] * 0 + self.pb[None, None, :1] * 0)[..., :1].expand(Bn, K, 1)
            zp = self.pb[None, None, None, :].expand(Bn, K, PT, NP)
            za = (act @ self.A)[:, :, None, :].expand(Bn, K, PT, NA)
            return torch.cat([zv, zp, za], -1)

        def predict(self, z):
            N, T, P_, D_ = z.shape
            return self.predictor(z.reshape(N, T * P_, D_)).reshape(N, T, P_, D_)

        def replace_actions_from_z(self, z, act):
            z[..., -NA:] = (act @ self.A)[:, :, None, :].expand(z.shape[0], z.shape[1], z.shape[2], NA)
            return z

    class BadWorld(World):                       # predict differs from the predictor's own forward (check 1 failure case)
        def predict(self, z):
            return super().predict(z) * 1.02

    class LeakyWorld(World):                     # the action replacement also changes the visual part (check 2 failure case)
        def replace_actions_from_z(self, z, act):
            z = super().replace_actions_from_z(z, act)
            z[..., 0] = z[..., 0] + 1.0
            return z
    return World, BadWorld, LeakyWorld


ROLE = {"a026": "extrap", "a040": "extrap", "a060": "trained", "a080": "interp", "ind": "trained", "a125": "interp", "a160": "trained", "a200": "extrap", "a248": "extrap"}


def toy_rows(cfg2, n_train=6, n_test=4):
    levels = list(cfg2["data"]["levels"])
    rows = []
    for lv in ("a060", "ind", "a160"):
        for r in range(n_train):
            rows.append({"part": "train", "level": lv, "role": "trained", "split": lv + "_train", "name": "e%d" % r, "rank_in_level": r, "nominal_log_area": float(np.log(cfg2["data_impl"]["area_ratio"][lv]))})
    for lv in levels:
        for r in range(n_test):
            rows.append({"part": "test", "level": lv, "role": ROLE[lv], "split": lv + "_test", "name": "e%d" % r, "rank_in_level": r, "nominal_log_area": float(np.log(cfg2["data_impl"]["area_ratio"][lv]))})
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


def toy_cache(d, cfg2, World, seed=0):
    import torch
    from exp002 import model_io as M
    rng = np.random.RandomState(seed)
    rows = toy_rows(cfg2)
    E = len(rows)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    frames = rng.randint(0, 256, size=(E, 13, 8, 8, 3)).astype(np.uint8)
    actions = (rng.randn(E, 60, 6) * 0.1).astype(np.float32)
    torch.manual_seed(seed)
    w = World().eval()
    mean, std = torch.zeros(6), torch.ones(6)
    with torch.no_grad():
        x = M.frames_to_float(frames)
        acts = M.acts_from_raw(torch.as_tensor(actions), mean, std)
        z = M.encode_batch(w, x, acts)
    tok = z[..., :NV].half().numpy()
    np.save(d / "frames_u8.npy", frames)
    np.save(d / "actions_raw.npy", actions)
    np.save(d / "tokens_dino.npy", tok)
    B.write_json(rows, d / "episodes.json")
    B.write_json({"encoder_fingerprint": "toy"}, d / "meta.json")
    (d / "DONE").write_text("ok\n")
    return w, rows, mean, std


class Patch:
    """Temporarily set exp002 model_io constants to the toy sizes."""

    def __enter__(self):
        from exp002 import model_io as M
        self.M, self.old = M, (M.P_TOK, M.D_VIS)
        M.P_TOK, M.D_VIS = PT, NV
        return self

    def __exit__(self, *a):
        self.M.P_TOK, self.M.D_VIS = self.old


def toy_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["impl"]["spatial_image_px"] = 4
    c["impl"]["batch_episodes"] = 5
    return c


# ------------------------------------------------------------------------------------------------ tests
def t_config(cfg, cfg2):
    print("C0 config")
    for n, ok, d in B.config_checks(cfg, cfg2):
        check("config: " + n, ok, d)
    c0 = copy.deepcopy(cfg)
    c0["pilot"], c0["approved"]["gpu_main"] = True, False
    bad = B.flag_problems(c0)
    check("main run refused while pilot true / gpu_main false", len(bad) >= 2, str(bad))
    c2 = copy.deepcopy(cfg)
    c2["pilot"], c2["approved"]["gpu_main"] = False, True
    check("main run allowed only with pilot false and gpu_main true", B.flag_problems(c2) == [])
    c3 = copy.deepcopy(c2)
    c3["approved"]["gpu_main"] = False
    check("gpu_main false alone refuses", len(B.flag_problems(c3)) == 1)


def t_nodes_and_modes(cfg, cfg2):
    print("C1 nodes and modes (toy model)")
    import torch
    from exp002 import model_io as M
    from exp002 import probes as PR
    from exp004 import deep as DP
    from . import gpu as G
    World, BadWorld, LeakyWorld = toy_classes()
    with Patch(), tempfile.TemporaryDirectory() as td:
        w, rows, mean, std = toy_cache(td, cfg2, World)
        C = G.load_cache(td)
        x = M.frames_to_float(np.asarray(C["frames_u8"][:5]))
        acts = M.acts_from_raw(torch.as_tensor(np.array(C["actions_raw"][:5], copy=True)), mean, std)
        with torch.no_grad():
            z_all = M.encode_batch(w, x, acts)
            nodes = G.node_list(w.predictor, z_all[:, 0:1].reshape(5, PT, -1))
            ref = w.predict(z_all[:, 0:1])
            check("8 nodes", len(nodes) == 8)
            check("out node == model.predict", torch.allclose(nodes[-1].reshape(5, 1, PT, -1), ref, atol=1e-6))
            check("h0 == input + pos embedding", torch.allclose(nodes[0], z_all[:, 0] + w.predictor.pos_embedding, atol=1e-6))
            h = z_all[:, 0] + w.predictor.pos_embedding
            for j, (a, f) in enumerate(w.predictor.transformer.layers):
                h = a(h) + h
                h = f(h) + h
                check("h%d == block %d output" % (j + 1, j + 1), torch.allclose(nodes[j + 1], h, atol=1e-6))
            check("out == norm(h6)", torch.allclose(nodes[-1], w.predictor.transformer.norm(nodes[6]), atol=1e-6))
            lay = G.layout(w, NV, z_all.shape[-1])
            check("layout proprio/action slices", lay["proprio"] == slice(NV, NV + NP) and lay["action"] == slice(NV + NP, NV + NP + NA))
            roll = M.rollout(w, z_all, acts, 0, 12, 1)
            res = {}
            for mode in MODES:
                res[mode] = G.run_mode(w, z_all, acts, mode, 12, lay, NV, keep_patches=True, capture=True)
            check("open_loop out node == exp002 model_io.rollout (pooled, fp16 cast)", np.allclose(res["open_loop"][0][:, :, 7], PR.pool(roll.half().numpy()), atol=0))
            from exp006 import extract as X6
            tfp = X6.teacher_forced(w, z_all, 0, 12, 1)
            check("teacher_forced out node == 006 extract.teacher_forced (pooled)", np.allclose(res["teacher_forced"][0][:, :, 7], PR.pool(tfp.half().numpy()), atol=0))
            check("step 1 identical in all modes, all nodes", all(np.array_equal(res[m][0][:, 0], res["teacher_forced"][0][:, 0]) for m in MODES))
            check("open_loop differs from teacher_forced at step 2", float(np.abs(res["open_loop"][0][:, 1] - res["teacher_forced"][0][:, 1]).max()) > 1e-4)
            # proprio reset: the proprio part of the context of step k is the real encoded one; the toy encoder's proprio is constant, so the OL proprio part is checked against it
            cap = res["open_loop_proprio_reset"][1]
            same = all(torch.equal(cap["inputs"][k][..., lay["proprio"]], z_all[:, k:k + 1, :, lay["proprio"]]) for k in range(1, 12))
            check("proprio_reset: proprio part of every context == real encoded proprio of that frame", same)
            check("proprio_reset visual part follows the model's own output", all(torch.equal(cap["inputs"][k][..., :NV], cap["outs"][k - 1][..., :NV]) for k in range(1, 12)))
            # make the model's proprio output differ from the real value to see the reset act: perturb nothing; instead verify that in open_loop the proprio part is NOT the real one
            capo = res["open_loop"][1]
            diff = max(float((capo["inputs"][k][..., lay["proprio"]] - z_all[:, k:k + 1, :, lay["proprio"]]).abs().max()) for k in range(1, 12))
            check("open_loop keeps the predicted proprio part (differs from real)", diff > 1e-4, "max diff %.3g" % diff)
            check("proprio_reset and open_loop differ from step 2 on", float(np.abs(res["open_loop"][0][:, 1] - res["open_loop_proprio_reset"][0][:, 1]).max()) > 1e-5)
            pbm = {m: res[m][0] for m in MODES}
            caps = {m: res[m][1] for m in MODES}
            r = G.model_checks(w, z_all, acts, lay, NV, 12, cfg, caps, pbm)
            check("model_checks pass on the toy model", r["check1_pass"] and r["check2_pass"] and r["check3_pass"], str({k: v for k, v in r.items() if k.endswith("rel_step1") or k.endswith("all_steps")}))
            # failure cases
            w2 = BadWorld().eval()
            w2.load_state_dict(w.state_dict())
            z2 = M.encode_batch(w2, x, acts)
            res2 = {m: G.run_mode(w2, z2, acts, m, 12, lay, NV, capture=True) for m in MODES}
            try:
                r2 = G.model_checks(w2, z2, acts, lay, NV, 12, cfg, {m: res2[m][1] for m in MODES}, {m: res2[m][0] for m in MODES})
                check("check 1 fails when model.predict differs from the nodes' out", r2["check1_pass"] is False, "rel %.3g" % r2["check1_out_vs_predict_rel_step1"])
            except Exception as e:
                check("check 1 failure case ran", False, repr(e))
            w3 = LeakyWorld().eval()
            w3.load_state_dict(w.state_dict())
            z3 = M.encode_batch(w3, x, acts)
            res3 = {m: G.run_mode(w3, z3, acts, m, 12, lay, NV, capture=True) for m in MODES}
            r3 = G.model_checks(w3, z3, acts, lay, NV, 12, cfg, {m: res3[m][1] for m in MODES}, {m: res3[m][0] for m in MODES})
            check("check 2 fails when the step boundary is not an identity", r3["check2_pass"] is False, str(r3["check2_worst_rel_by_mode"]["open_loop"]))
            pb2 = {m: res[m][0].copy() for m in MODES}
            pb2["open_loop"][:, 0, 3] += 1e-3
            r4 = G.model_checks(w, z_all, acts, lay, NV, 12, cfg, caps, pb2)
            check("check 3 fails when step 1 of OL differs from TF by 1e-3", r4["check3_pass"] is False)
            # extract_run refuses to write when a check fails
            cfgt = toy_cfg(cfg)
            tfail = tempfile.mkdtemp()
            try:
                G.extract_run(cfgt, cfg2, {"train": td, "acwm_src": td}, "exp002_single_ind_s0", torch.device("cpu"), C, tfail, d_vis=NV, model_bundle=(w2, None, 0, "toy", mean, std))
                check("extract_run raises CheckFailed on a failing model", False)
            except B.CheckFailed:
                check("extract_run raises CheckFailed on a failing model", True)
                check("no DONE / pooled.npy left after a failed check", not (Path(tfail) / "DONE").exists() and not (Path(tfail) / "pooled.npy").exists())


def t_extract_and_analysis(cfg, cfg2):
    print("C2 toy extract -> analyze -> figures")
    import torch
    from . import gpu as G, analysis as A, prep as P, stages as S, figures as FG
    World, _, _ = toy_classes()
    cfgt = toy_cfg(cfg)
    with Patch(), tempfile.TemporaryDirectory() as td:
        data = Path(td) / "data"
        w, rows, mean, std = toy_cache(data, cfg2, World)
        C = G.load_cache(data)
        out = Path(td) / "out"
        paths = {"out": out, "exp": Path(td) / "exp", "logs": Path(td) / "logs", "data": data, "train": td, "acwm_src": td, "action_stats": None, "ref006": None}
        od = B.out_dir(paths, True)
        runs = ["exp002_single_ind_s0"]
        t0 = time.time()
        meta = G.extract_run(cfgt, cfg2, paths, runs[0], torch.device("cpu"), C, od / "extract" / runs[0], d_vis=NV, model_bundle=(w, None, 0, "toy", mean, std))
        check("extract wrote DONE, pooled.npy, spatial.npz, meta.json", all((od / "extract" / runs[0] / f).exists() for f in ("DONE", "pooled.npy", "spatial.npz", "meta.json")))
        pooled = np.load(od / "extract" / runs[0] / "pooled.npy")
        check("pooled shape (E,3,12,8,d)", pooled.shape == (len(rows), 3, 12, 8, NV), str(pooled.shape))
        check("meta checks pass, spatial rows = 6 (3 levels x 2 ranks)", meta["checks"]["check1_pass"] and meta["checks"]["check2_pass"] and meta["checks"]["check3_pass_all_rows"] and len(meta["spatial_rows"]) == 6)
        sp = np.load(od / "extract" / runs[0] / "spatial.npz")
        check("spatial arrays shapes", sp["enc"].shape == (6, 13, PT, NV) and sp["tf"].shape == (6, 12, PT, NV) and sp["frames"].shape == (6, 13, 4, 4, 3), str(sp["frames"].shape))
        check("spatial episodes are levels a026/ind/a248 ranks 0,1", [rows[i]["level"] for i in sp["rows"]] == ["a026", "a026", "ind", "ind", "a248", "a248"] and [rows[i]["rank_in_level"] for i in sp["rows"]] == [0, 1] * 3)
        # pool + copy data dir like the stage does
        (od / "data").mkdir(parents=True, exist_ok=True)
        P.pool_tokens(data, od / "data" / "pooled_tokens.npy")
        for f in ("episodes.json", "meta.json"):
            (od / "data" / f).write_bytes((data / f).read_bytes())
        # analysis
        ctx = A.Ctx(cfgt, cfg2, rows)
        pt = np.load(od / "data" / "pooled_tokens.npy")
        check("pooled tokens == fp16-cast patch mean of the cache", np.allclose(pt, np.load(data / "tokens_dino.npy").astype(np.float32).mean(-2), atol=0))
        # transfer probe equals exp002 evalgrid.fit_apply_cells
        models = A.fit_transfer(ctx, pt)
        sets = {"s": (pooled[ctx.Etr:, 1, 4, 7][:, None, :], ctx.nominal)}
        _, pm, _ = ctx.EG.fit_apply_cells(cfg2, "linear_pooled", pt[:ctx.Etr][:, :, None, :], ctx.Yp[:ctx.Etr], ctx.frames_tr, sets, ctx.seeds)
        from exp002 import directions as D
        mine = np.stack([D.ridge_predict(m, pooled[ctx.Etr:, 1, 4, 7]) for m in models])
        check("transfer probe == exp002 evalgrid.fit_apply_cells predictions", np.allclose(mine, pm["s"], atol=1e-9), "max %.3g" % np.abs(mine - pm["s"]).max())
        res = A.analyze(cfgt, cfg2, paths, True)
        check("analyze returns cells for 3 probe kinds", set(res["cells"]) == {"retrained", "fixed_ruler", "transfer"})
        r = res["cells"]["retrained"][runs[0]]
        check("retrained cube shapes (3,12,8)", r["r2_unseen"].shape == (3, 12, 8) and r["level_mean_pred"].shape == (3, 12, 8, 9) and r["r2_probe_seeds_unseen"].shape == (5, 3, 12, 8))
        check("transfer cube shape (3,12,1)", res["cells"]["transfer"][runs[0]]["r2_unseen"].shape == (3, 12, 1))
        check("step 1: OL == TF == reset in every cell of the retrained cube", np.array_equal(r["r2_unseen"][0, 0], r["r2_unseen"][1, 0]) and np.array_equal(r["r2_unseen"][2, 0], r["r2_unseen"][1, 0]))
        check("mode_diff open_loop_minus_teacher_forced == cube difference", np.allclose(res["mode_diff"]["retrained"][runs[0]]["open_loop_minus_teacher_forced"]["r2_unseen"], r["r2_unseen"][0] - r["r2_unseen"][1], atol=0, equal_nan=True))
        check("node_diff == difference along nodes", np.allclose(res["node_diff"]["retrained"][runs[0]]["r2_unseen"], np.diff(r["r2_unseen"], axis=-1), equal_nan=True) and res["node_diff"]["retrained"][runs[0]]["r2_unseen"].shape == (3, 12, 7))
        check("spatial maps computed with passing assertions", runs[0] in res["spatial_maps"] and res["spatial_maps"][runs[0]]["checks"]["pass"], str(res["spatial_maps"][runs[0]]["checks"]))
        sm = res["spatial_maps"][runs[0]]
        check("spatial map array shapes (6,12,4,4)", np.asarray(sm["sources"]["open_loop"]).shape == (6, 12, 4, 4))
        check("check 4 recorded not_checked_smoke for smoke", res["check4_reproduce_006"]["status"] == "not_checked_smoke")
        check("interpretation field absent until write; no verdict text in analysis dict", "interpretation" not in res or res["interpretation"] is None)
        # write results + figures on the toy results
        res.update({"interpretation": None, "mode": "smoke", "config": {}})
        S.write_results(res, Path(td) / "results_toy.json")
        with open(Path(td) / "results_toy.json", encoding="utf-8") as fh:
            loaded = json.load(fh)
        figs = FG.build(loaded, Path(td) / "figs", {runs[0]: od / "extract" / runs[0] / "spatial.npz"})
        check("figures built from results.json (png files)", len(figs) >= 5 and all((Path(td) / "figs" / f).stat().st_size > 1000 for f in figs), str(figs))
        check("plotted_values_022.json written and small", (Path(td) / "figs" / "plotted_values_022.json").stat().st_size < 3e6)
        # NaN guard check for check4_vs_006 and gpu._rel
        from . import gpu as G
        import torch as _t
        nan_cube = {"r1": {"transfer": {"r2_unseen": np.array([[[float("nan")]], [[0.5]], [[0.5]]])}, "retrained": {"r2_unseen": np.zeros((3, 1, 8))}}}
        nan_ref = {"F": {"runs": {"r1": {"transfer": {"open_loop": {"r2": {"unseen": [0.5]}}, "teacher_forced": {"r2": {"unseen": [0.5]}}}, "retrained": {"open_loop": {"r2": {"unseen": [0.0]}}, "teacher_forced": {"r2": {"unseen": [0.0]}}}}}}}
        check("check4_vs_006 fails when NaN is present (no silent NaN pass)", A.check4_vs_006(cfgt, nan_ref, nan_cube, 1e-4)["pass"] is False and not np.isfinite(G._rel(_t.tensor([float("nan")]), _t.tensor([1.0]))))
        # stage_analyze: a failed check 3 writes no results.json and returns 3
        import argparse
        pz = np.load(od / "extract" / runs[0] / "pooled.npy", mmap_mode="r+")
        pz[0, 0, 0, 2, 0] += 1e-3                       # OL step 1 differs from TF
        pz.flush()
        del pz
        args = argparse.Namespace(smoke=True, runs=None)
        pe = {**paths, "exp": Path(td) / "exp"}
        (Path(td) / "exp").mkdir(exist_ok=True)
        rc = S.stage_analyze(cfgt, cfg2, pe, args)
        check("check 3 failure: stage_analyze returns 3, writes no results_smoke.json, writes check_failed.json", rc == 3 and not (Path(td) / "exp" / "results_smoke.json").exists() and (od / "check_failed.json").exists())


def t_planted(cfg, cfg2):
    print("C3 planted signals: cell indexing of retrained / fixed_ruler")
    from . import analysis as A
    rows = toy_rows(cfg2, 30, 12)
    ctx = A.Ctx(copy.deepcopy(cfg), cfg2, rows)
    rng = np.random.RandomState(1)
    E, d = ctx.E, 6
    pooled = rng.randn(E, 3, 12, 8, d).astype(np.float32)
    lab = np.concatenate([np.array([r["nominal_log_area"] for r in rows if r["part"] == "train"]), ctx.nominal])
    # retrained: signal only in mode 2 (index 1 = teacher_forced), step index 3, node 5
    pooled[:, 1, 3, 5, 0] = lab * 3 + 0.01 * rng.randn(E)
    cr = A.retrained_cube(ctx, pooled)
    r2 = cr.a["r2_unseen"]
    check("retrained: planted cell (mode 1, step 3, node 5) has R2 near 1", r2[1, 3, 5] > 0.95, "%.3f" % r2[1, 3, 5])
    other = np.delete(r2.reshape(-1), np.ravel_multi_index((1, 3, 5), r2.shape))
    check("retrained: all other cells are far below the planted one", np.nanmax(other) < 0.5, "max other %.3f" % np.nanmax(other))
    check("common-variance R2 equals R2 when the role holds all levels (role all)", abs(cr.a["r2c_all"][1, 3, 5] - cr.a["r2_all"][1, 3, 5]) < 1e-9)
    check("common-variance R2 differs from split R2 for a role with smaller label variance (trained)", abs(cr.a["r2c_trained"][1, 3, 5] - cr.a["r2_trained"][1, 3, 5]) > 1e-6)
    # level means of the planted cell follow the labels
    lm = cr.lm[1, 3, 5]
    check("level mean predictions of the planted cell follow the level labels", np.corrcoef(lm, np.array([np.log(cfg2["data_impl"]["area_ratio"][l]) for l in ctx.levels]))[0, 1] > 0.99)
    # fixed ruler: signal at node 2 in TF steps 0..11 and in OL (mode 0) at steps 5.. with the same slope; nothing in reset
    pooled = rng.randn(E, 3, 12, 8, d).astype(np.float32)
    for k in range(12):
        pooled[:, 1, k, 2, 0] = lab * 2 + 0.01 * rng.randn(E)
    for k in range(5, 12):
        pooled[:, 0, k, 2, 0] = lab * 2 + 0.01 * rng.randn(E)
    cf = A.fixed_ruler_cube(ctx, pooled)
    check("fixed_ruler: TF cells of node 2 high (fitted ruler)", cf.a["r2_unseen"][1, :, 2].min() > 0.9)
    check("fixed_ruler: OL cells of node 2 high only where planted", cf.a["r2_unseen"][0, 5:, 2].min() > 0.9 and cf.a["r2_unseen"][0, :5, 2].max() < 0.5)
    check("fixed_ruler: reset mode and other nodes low", np.nanmax(cf.a["r2_unseen"][2, :, 2]) < 0.5 and np.nanmax(cf.a["r2_unseen"][1][:, [0, 1, 3, 4, 5, 6, 7]]) < 0.5)
    # check 4
    run_cubes = {"r": {"transfer": {"r2_unseen": np.full((3, 12, 1), 0.5)}, "retrained": {"r2_unseen": np.full((3, 12, 8), 0.7)}}}
    ref = {"F": {"runs": {"r": {"transfer": {m: {"r2": {"unseen": [0.5] * 12}} for m in ("open_loop", "teacher_forced")}, "retrained": {m: {"r2": {"unseen": [0.7] * 12}} for m in ("open_loop", "teacher_forced")}}}}}
    c4 = A.check4_vs_006(cfg, ref, run_cubes, 0.005)
    check("check 4 passes when the cells equal 006", c4["pass"] and c4["max_abs_diff"] == 0.0)
    ref["F"]["runs"]["r"]["retrained"]["open_loop"]["r2"]["unseen"][4] = 0.71
    c4 = A.check4_vs_006(cfg, ref, run_cubes, 0.005)
    check("check 4 fails when one 006 value differs by 0.01", (not c4["pass"]) and abs(c4["max_abs_diff"] - 0.01) < 1e-9)
    pooled2 = pooled.copy()
    pooled2[3, 0, 0, 4, 1] += 1e-4
    same3 = np.repeat(pooled[:, 1:2], 3, 1)
    check("check 3 from pooled: equal arrays pass, 1e-4 difference fails", A.check3_from_pooled(same3, 1e-6)["pass"] and not A.check3_from_pooled(np.concatenate([pooled2[:, 0:1], pooled[:, 1:3]], 1), 1e-6)["pass"])


def t_spatial_fail(cfg, cfg2):
    print("C4 spatial map assertions")
    from . import analysis as A, gpu as G
    import torch
    World, _, _ = toy_classes()
    cfgt = toy_cfg(cfg)
    with Patch(), tempfile.TemporaryDirectory() as td:
        data = Path(td) / "data"
        w, rows, mean, std = toy_cache(data, cfg2, World)
        C = G.load_cache(data)
        paths = {"out": Path(td), "train": td, "acwm_src": td}
        ed = Path(td) / "ex"
        G.extract_run(cfgt, cfg2, paths, "exp002_single_ind_s0", torch.device("cpu"), C, ed, d_vis=NV, model_bundle=(w, None, 0, "toy", mean, std))
        ctx = A.Ctx(cfgt, cfg2, rows)
        pt = np.load(data / "tokens_dino.npy").astype(np.float32).mean(-2)
        models = A.fit_transfer(ctx, pt)
        pooled = np.load(ed / "pooled.npy")
        with np.load(ed / "spatial.npz") as _spz:
            sp = {k: _spz[k] for k in _spz.files}
        out = A.spatial_maps(cfgt, ctx, models, sp, pooled, "r")
        check("spatial assertions pass on the toy extraction (patch mean == pooled)", out["checks"]["pass"], str(out["checks"]))
        sp2 = dict(sp)
        sp2["tf"] = sp["tf"].copy()
        sp2["tf"][0, 3, 5] += np.float16(0.5)
        try:
            A.spatial_maps(cfgt, ctx, models, sp2, pooled, "r")
            check("spatial assertion fails when a patch latent no longer matches the pooled one", False)
        except B.CheckFailed:
            check("spatial assertion fails when a patch latent no longer matches the pooled one", True)


def t_misc(cfg, cfg2):
    print("C5 misc")
    from . import gpu as G
    fr = np.arange(2 * 13 * 8 * 8 * 3).reshape(2, 13, 8, 8, 3).astype(np.uint8)
    ds = G.downscale_frames(fr, 4)
    check("downscale block mean", ds.shape == (2, 13, 4, 4, 3) and ds[0, 0, 0, 0, 0] == np.rint(fr[0, 0, :2, :2, 0].astype(np.float32).mean()))
    rows = toy_rows(cfg2)
    from . import prep as P
    sel = P.select_rows(rows, 2, 3, ["a060", "ind", "a160"])
    check("mini row selection: 3 levels x 3 train + 9 levels x 2 test, train first", len(sel) == 9 + 18 and all(rows[i]["part"] == "train" for i in sel[:9]))
    with tempfile.TemporaryDirectory() as td:
        paths = {"out": Path(td)}
        cfg_ = copy.deepcopy(cfg)
        B.attempts_record(paths, "k", False)
        B.attempts_record(paths, "k", False)
        B.attempts_record(paths, "k", False)
        try:
            B.attempts_check(cfg_, paths, "k")
            check("attempts: 3 failures stop the stage", False)
        except RuntimeError:
            check("attempts: 3 failures stop the stage", True)


def _src_snapshot():
    exps = B.EXP_DIR.parent
    snap = {}
    for sub in ("002_single_size_sweep/src", "004_depth_truncation/src", "006_size_readout_reanalysis/src"):
        d = exps / sub
        if d.exists():
            for p in sorted(d.rglob("*.py")):
                st = p.stat()
                snap[str(p)] = (st.st_size, st.st_mtime_ns)
    return snap


def run(cfg, cfg2, paths):
    t0 = time.time()
    before_snap = _src_snapshot()
    for f in (t_config, t_nodes_and_modes, t_extract_and_analysis, t_planted, t_spatial_fail, t_misc):
        try:
            f(cfg, cfg2)
        except Exception as e:                                                 # noqa: BLE001
            import traceback
            traceback.print_exc()
            check("%s ran without exception" % f.__name__, False, repr(e))
    after_snap = _src_snapshot()
    check("002/004/006 src folders unmodified by selftest", before_snap == after_snap)
    print("\nselftest: %d passed, %d failed (%.0fs)" % (len(PASS), len(FAIL), time.time() - t0))
    for n in FAIL:
        print("  FAILED:", n)
    return 0 if not FAIL else 1
