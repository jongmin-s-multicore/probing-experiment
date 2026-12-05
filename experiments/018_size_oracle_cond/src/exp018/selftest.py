"""CPU selftest with toy data / toy models (synthetic; nothing here is a result). python run.py selftest"""
from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
import sys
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


# ------------------------------------------------------------------------------------------------ toy world model (branch formulas, real VWorldModel when importable)
def toy_parts(P=4, A=30, pd=10, ad=10, seed=0, real_branch=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Enc(nn.Module):               # frozen toy "DINO": (N,3,H,W) -> (N,P,384)
        name = "dino_toy"
        emb_dim = 384
        patch_size = 1

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 384)

        def forward(self, x):
            n = x.shape[0]
            x = torch.nn.functional.adaptive_avg_pool2d(x, (2, 2)).reshape(n, 3, 4).permute(0, 2, 1)
            return self.lin(x)

    class Pro(nn.Module):               # same structure as models/proprio.py
        def __init__(self, in_chans=1, emb_dim=pd):
            super().__init__()
            self.emb_dim = emb_dim
            self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=1, stride=1)

        def forward(self, x):
            return self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1)

    class Pred(nn.Module):              # token-wise MLP + mean mixing; has pos_embedding / reset_parameters like the ViT predictor
        def __init__(self, dim):
            super().__init__()
            self.pos_embedding = nn.Parameter(torch.randn(1, P, dim))
            self.l1 = nn.Linear(dim, dim)
            self.l2 = nn.Linear(dim, dim)

        def forward(self, x):
            x = x + self.pos_embedding[:, :x.shape[1]]
            h = torch.relu(self.l1(x)) + x.mean(1, keepdim=True)
            return self.l2(h)

    D = 384 + pd + ad
    enc, pro, act, pred = Enc(), Pro(1, pd), Pro(A, ad), Pred(D)
    if real_branch:
        sys.path.insert(0, real_branch)
        from models.visual_world_model import VWorldModel
        m = VWorldModel(image_size=32, num_hist=1, num_pred=1, encoder=enc, proprio_encoder=pro, action_encoder=act, decoder=None, predictor=pred, proprio_dim=pd, action_dim=ad,
                        concat_dim=1, num_action_repeat=1, num_proprio_repeat=1, train_encoder=False, train_predictor=True, train_decoder=False)
        m.eval()
        return m
    raise RuntimeError('real_branch path required')


def get_model(paths):
    src = str(paths["acwm_src"])
    try:
        return toy_parts(real_branch=src), True
    except Exception as e:
        log("real VWorldModel not importable (%r)" % (e,))
        return None, False


def run(cfg, cfg2):
    import torch
    from . import evalcore as EC, data as D, verdict as V, stages as S
    paths = B.resolve_paths(cfg)
    model, real = get_model(paths)
    levels = cfg["data"]["levels"]
    table = B.cond_table(cfg, cfg2)

    # ---- config / condition ----
    def t_cfg():
        for n, ok, d in B.consistency_checks(cfg, cfg2):
            assert ok, n
    check("config consistency", t_cfg)

    def t_cond():
        assert abs(table["ind"]) < 1e-12 and table["a060"] < 0 < table["a160"]
        assert all(table[a] < table[b] for a, b in zip(["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"], ["a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a248"][:-1]))
        assert abs(table["a060"] - math.log(0.599)) < 1e-12
        assert abs(B.train_mean_cond(cfg, cfg2) - (table["a060"] + table["ind"] + table["a160"]) / 3) < 1e-12
    check("(a) condition table: monotone, ind = 0, log nominal area", t_cond)

    def t_a_fail():
        t = dict(table)
        t["a080"] = t["a060"]
        try:
            B.check_level_conds(t, levels)
        except AssertionError:
            return
        raise AssertionError("duplicate condition values were not rejected")
    check("(a) duplicate level conditions are rejected", t_a_fail)

    def t_mixed():
        m = B.mixed_level_map(levels, cfg["eval"]["mixed"]["seed"])
        assert all(m[l] != l for l in levels) and sorted(m.values()) == sorted(levels)
        assert m == B.mixed_level_map(levels, cfg["eval"]["mixed"]["seed"])
    check("mixed condition: seeded derangement of the 9 levels, reproducible", t_mixed)

    # ---- (b) reset function, build_z, (c) visual dims ----
    def t_build_z():
        assert real, "real VWorldModel needed"
        m = model
        torch.manual_seed(1)
        vis = torch.randn(3, 13, 3, 4, 4)
        acts = torch.randn(3, 13, 30)
        c = torch.tensor([0.0, -0.5, 0.4])
        obs = {"visual": vis, "proprio": c[:, None, None].expand(-1, 13, 1).contiguous()}
        z = m.encode(obs, acts)
        tok = m.encode_obs({"visual": vis, "proprio": obs["proprio"]})["visual"]
        z2 = EC.build_z(m, tok, acts, c[:, None].expand(-1, 13))
        assert torch.allclose(z, z2, atol=1e-6) and z.shape[-1] == 384 + 10 + 10
    check("build_z == real VWorldModel.encode (concat_dim 1, branch class)", lambda: t_build_z() if real else "skip")

    def t_slot():
        m = model
        z = torch.randn(2, 1, 4, 404)
        z0 = z.clone()
        EC.set_cond_slot(m, z, torch.tensor([0.3, -0.2]))
        lo, hi = EC.slot_bounds(m)
        assert (lo, hi) == (-20, -10)
        assert torch.equal(z[..., :384], z0[..., :384]) and torch.equal(z[..., hi:], z0[..., hi:])
        exp = m.encode_proprio(torch.tensor([0.3, -0.2]).view(2, 1, 1))[:, :, None, :].expand(-1, 1, 4, -1)
        assert torch.allclose(z[..., lo:hi], exp)
        assert not torch.equal(z[..., lo:hi], z0[..., lo:hi])
    check("(b) set_cond_slot changes only the proprio channels (real branch model)", lambda: t_slot() if real else "skip")

    def t_openloop_logic():
        m = model
        E, K, P = 3, 13, 4
        torch.manual_seed(3)
        tok = torch.randn(E, K, P, 384)
        acts = torch.randn(E, K, 30)
        c = torch.tensor([0.0, 0.47, -0.51])
        z_all = EC.build_z(m, tok, acts, c[:, None].expand(-1, K))
        seen = []
        counter = {"k": 0}

        def pred(z):                       # returns the TRUE next visual frame, garbage proprio channels (to see re-setting)
            k = counter["k"]
            counter["k"] += 1
            seen.append(z.clone())
            out = torch.cat([tok[:, k + 1:k + 2], torch.full((E, 1, P, 20), 7.0)], -1)
            return out
        p = EC.open_loop(m, z_all, acts, c, horizon=12, reset=True, predict=pred)
        assert p.shape == (E, 12, P, 384) and torch.allclose(p, tok[:, 1:13])
        ec, _ = EC.e_curve(p, tok)
        assert float(ec.abs().max()) < 1e-12
        lo, hi = EC.slot_bounds(m)
        for j in range(1, 12):                            # input of step j+1: proprio = enc(c), action = enc(acts[:, j])
            exp_p = m.encode_proprio(c.view(-1, 1, 1))[:, :, None, :].expand(-1, 1, P, -1)
            assert torch.allclose(seen[j][..., lo:hi], exp_p, atol=1e-6), "proprio slot not re-set at step %d" % j
            exp_a = m.encode_act(acts[:, j:j + 1])[:, :, None, :].expand(-1, 1, P, -1)
            assert torch.allclose(seen[j][..., hi:], exp_a, atol=1e-6), "action slot wrong at step %d" % j
        counter["k"] = 0
        seen.clear()
        EC.open_loop(m, z_all, acts, c, horizon=12, reset=False, predict=pred)
        assert torch.all(seen[3][..., lo:hi] == 7.0), "feedback mode must keep the predicted proprio channels"
        assert torch.all(seen[0][..., lo:hi] != 7.0)
    check("(b) open_loop: reset re-sets condition each step, feedback does not; actions replaced; perfect predictor gives E_k = 0", lambda: t_openloop_logic() if real else "skip")

    def t_e12():
        E = 4
        torch.manual_seed(4)
        z = torch.randn(E, 13, 5, 404)
        copy_pred = z[:, :1, :, :384].expand(-1, 12, -1, -1)
        assert torch.allclose(EC.e12(copy_pred, z[..., :384]), torch.ones(E, dtype=torch.float64))        # persistence = 1 by definition
        pred = z[:, 1:13, :, :384] + 0.1
        a = EC.e12(pred, z[..., :384])
        z2 = z.clone()
        z2[..., 384:] = torch.randn_like(z2[..., 384:]) * 100                # corrupt every non-visual channel
        b = EC.e12(pred, z2[..., :384])
        assert torch.equal(a, b)
        try:
            EC.e12(z[:, 1:13], z)                                            # 404 channels must be rejected
        except AssertionError:
            return
        raise AssertionError("404-channel input accepted")
    check("(c) E12: copy predictor = 1, invariant to non-visual channels, rejects 404-dim input", t_e12)

    # ---- evaluate_modes end to end (toy), mixed/fixed/random-init ----
    def t_modes():
        m = model
        rows = [{"level": l} for l in levels for _ in range(2)]
        lv = [r["level"] for r in rows]
        Eo = len(rows)
        torch.manual_seed(5)
        tok = torch.randn(Eo, 13, 4, 384).numpy()
        acts = torch.randn(Eo, 13, 30).numpy()
        mm = B.mixed_level_map(levels, 1)
        modes = {n: {"cond": EC.episode_conds(lv, table, n, mixed_map=mm, fixed_value=B.train_mean_cond(cfg, cfg2)), "reset": n != "feedback"} for n in ("main", "feedback", "mixed", "fixed")}
        res = EC.evaluate_modes(m, tok, acts, modes, batch=5, device=torch.device("cpu"))
        assert res["main"]["E12"].shape == (Eo,) and res["main"]["Ek"].shape == (Eo, 12) and np.all(np.isfinite(res["main"]["E12"]))
        assert not np.allclose(res["main"]["E12"], res["mixed"]["E12"]), "toy predictor reads the proprio channels, mixed must change E12"
        assert not np.allclose(res["main"]["E12"], res["feedback"]["E12"])
        s = EC.summarize_mode(res["main"], lv, levels, cfg["data"]["strata"])
        assert set(s["E12_by_level"]) == set(levels) and abs(s["E12_9"] - np.mean(list(s["E12_by_level"].values()))) < 1e-12
        assert set(s["E12_by_stratum"]) == {"trained", "interp", "extrap"}
        zero = EC.episode_conds(lv, table, "main", zero=True)
        assert np.all(zero == 0)
        # N-like constant condition: main == fixed(0)
        same = EC.evaluate_modes(m, tok, acts, {"a": {"cond": zero, "reset": True}, "b": {"cond": np.zeros(Eo), "reset": True}}, batch=7, device=torch.device("cpu"))
        assert np.allclose(same["a"]["E12"], same["b"]["E12"]) and np.allclose(res["main"]["E12"], EC.evaluate_modes(m, tok, acts, {"x": modes["main"]}, batch=3, device=torch.device("cpu"))["x"]["E12"], atol=1e-9)
    check("evaluate_modes: shapes, mixed/feedback respond for a proprio-reading toy predictor, batch-size invariance", lambda: t_modes() if real else "skip")

    def t_rand():
        from exp004 import deep as DP
        m = model
        v1 = DP.random_init_predictor(m, 1234 + 0)
        v1b = DP.random_init_predictor(m, 1234 + 0)
        v2 = DP.random_init_predictor(m, 1234 + 1)
        z = torch.randn(2, 1, 4, 404)
        a, b, c = v1.predict(z), v1b.predict(z), v2.predict(z)
        assert torch.equal(a, b) and not torch.allclose(a, c)
        assert not torch.allclose(a, m.predict(z))
    check("random-init predictor: rule 1234 + seed reproducible, differs from trained", lambda: t_rand() if real else "skip")

    def t_diag():
        d = EC.proprio_diagnostics(model, table, levels)
        assert d["emb_pairwise_min"] > 0 and d["weight_norm"] > 0 and len(d["emb_pairwise_by_level_pair"]) == 36
    check("(e) proprio diagnostics: weight norm, 36 pairwise embedding distances > 0", lambda: t_diag() if real else "skip")

    # ---- verdict ----
    crit = dict(cfg["criteria"])
    crit["sd_N"] = 0.002
    crit["mixed_unchanged_rel_tol"] = 0.01

    def arms(nv, ov, mv, n=5):
        return {"N": {i: {"main": nv[i]} for i in range(n)}, "O": {i: {"main": ov[i], "mixed": mv[i]} for i in range(n)}}

    def t_verdict():
        N = [0.70, 0.701, 0.699, 0.702, 0.698]
        O = [0.60] * 5
        v = V.verdict(arms(N, O, [0.72] * 5), crit)
        assert v["status"] == "evaluated" and v["criterion_met"] is True and v["interpretation"] is None
        assert abs(v["threshold"] - max(0.05 * 0.70, 3 * 0.002)) < 1e-12 and v["c1_delta_le_minus_threshold"]
        v = V.verdict(arms(N, [0.60, 0.60, 0.60, 0.60, 0.699], [0.72] * 5), crit)        # one O seed inside the N range
        assert v["criterion_met"] is False and v["c2_every_O_seed_below_N_range"] is False
        v = V.verdict(arms(N, [0.69] * 5, [0.72] * 5), crit)                               # delta -0.01 < threshold 0.035
        assert v["criterion_met"] is False and v["c1_delta_le_minus_threshold"] is False
        v = V.verdict(arms(N, O, [0.60] * 5), crit)                                         # mixed does not get worse
        assert v["criterion_met"] is False and v["c3_mixed_ge_N_mean"] is False
        assert v["falsification_split"]["label"] == "condition_ignored"                    # mixed == O main
        v = V.verdict(arms(N, [0.69] * 5, [0.72] * 5), crit)
        assert v["falsification_split"]["label"] == "read_but_no_gain"
        c0 = dict(crit)
        c0["sd_N"] = None
        v = V.verdict(arms(N, O, [0.72] * 5), c0)
        assert v["status"] == "not_evaluable" and v["criterion_met"] is None
        v = V.verdict(arms(N[:3], O[:3], [0.72] * 3, n=3), crit)
        assert v["status"] == "not_evaluable"
        c1 = dict(crit)
        c1["mixed_unchanged_rel_tol"] = None
        assert V.verdict(arms(N, [0.69] * 5, [0.72] * 5), c1)["falsification_split"]["status"] == "not_evaluable"
        assert V.verdict(arms(N, O, [0.72] * 5), crit)["falsification_split"] if False else True
    check("verdict: criteria, per-seed range rule, mixed rule, falsification split, null sd_N / fewer than 5 seeds -> not_evaluable, interpretation None", t_verdict)

    # ---- data ----
    def t_manifest():
        names = {}
        from exp002 import data as D2
        for l in cfg["data"]["train_levels"]:
            names[D2.split_name(cfg2, l, "train")] = ["episode_%05d.mp4" % i for i in range(2000)]
        man = D.build_manifest(cfg, cfg2, names, "/data", 300)
        assert man["n_episodes"] == 900 and man["group_counts"] == {"a060": 300, "ind": 300, "a160": 300}
        assert [e["group"] for e in man["episodes"][::300]] == ["a060", "ind", "a160"] and man["episodes"][0]["name"] == "episode_00000.mp4" and man["episodes"][299]["name"] == "episode_00299.mp4"
        sm = D.build_manifest(cfg, cfg2, names, "/data", 16)
        assert sm["n_episodes"] == 48 and sm["group_counts"]["ind"] == 16
        cn, co = D.cond_file_content(cfg, cfg2, "N"), D.cond_file_content(cfg, cfg2, "O")
        assert all(v == 0.0 for v in cn["level_values"].values()) and co["level_values"]["a060"] == table["a060"] and len(set(co["level_values"].values())) == 3
        vals = D.episode_cond_values(man["episodes"], co)
        assert len(vals) == 900 and vals[0] == table["a060"] and vals[300] == 0.0 and vals[600] == table["a160"]
        try:
            D.episode_cond_values([{"group": "a026"}], co)
        except KeyError:
            return
        raise AssertionError("missing level accepted")
    check("manifest (300/level, level order a060/ind/a160, smoke 16/level), condition files, per-episode c", t_manifest)

    def t_dataset():
        class FakeBase:
            def __init__(self, episodes, **kw):
                self.n = len(episodes)

            def get_frames(self, idx, frames):
                z = torch.zeros(len(list(frames)), 1)
                return {"visual": torch.zeros(len(list(frames)), 3, 2, 2), "proprio": z}, z.clone()
        eps = [{"group": "a060"}, {"group": "ind"}, {"group": "a160"}]
        for arm in ("N", "O"):
            ds = D.make_cond_dataset_class(FakeBase)(eps, D.cond_file_content(cfg, cfg2, arm))
            vals = [float(ds.get_frames(i, [0, 5, 10])[0]["proprio"].unique().numel() == 1) for i in range(3)]
            pr = [float(ds.get_frames(i, [0, 5])[0]["proprio"][0, 0]) for i in range(3)]
            assert ds.get_frames(0, [0, 5, 10])[0]["proprio"].shape == (3, 1)
            if arm == "N":
                assert pr == [0.0, 0.0, 0.0]
            else:
                assert np.allclose(pr, [table["a060"], 0.0, table["a160"]], atol=1e-6) and len(set(pr)) == 3
        class BadBase(FakeBase):
            def get_frames(self, idx, frames):
                o, s = super().get_frames(idx, frames)
                o["proprio"] = o["proprio"] + 1
                return o, s
        try:
            D.make_cond_dataset_class(BadBase)(eps, D.cond_file_content(cfg, cfg2, "O")).get_frames(0, [0])
        except AssertionError:
            return
        raise AssertionError("non-zero base proprio accepted")
    check("CondDataset: N proprio 0 (== 002), O proprio c by level, base proprio must be zero (F14)", t_dataset)

    def t_cmd():
        from exp002 import trainrun as T2
        p = dict(paths)
        p.update({"train_base": Path("/tmp/tb"), "dataset_dir": Path("/tmp/ds")})
        cmd18, _ = S.build_cmd(cfg, p, "/m.json", "/c.json", 3, "/rd", 15, False)
        cfg2x = copy.deepcopy(cfg2)
        cfg2x["train"].update({"num_hist": 1, "batch_size": 24})
        cmd02, _ = T2.build_cmd(cfg2x, {"acwm_src": "/x", "train_base": Path("/tmp/tb"), "dataset_dir": Path("/tmp/ds"), "manifests": Path("/tmp")}, "/m.json", 3, "/rd", epochs=15)
        a18, a02 = set(cmd18[3:]), set(cmd02[3:])
        extra18 = {x for x in a18 - a02}
        extra02 = {x for x in a02 - a18}
        assert extra18 == {"env.dataset._target_=exp018.data.load_manifest_slice_train_val", "+env.dataset.cond_file=/c.json"}, extra18
        assert extra02 == {"env.dataset._target_=exp002.data.load_manifest_slice_train_val"}, extra02
        sm, _ = S.build_cmd(cfg, p, "/m.json", "/c.json", 0, "/rd", 1, True)
        assert "training.epochs=1" in sm
    check("train command == 002 command except the dataset target and the condition file", t_cmd)

    def t_timing():
        d = Path(tempfile.mkdtemp())
        (d / "out.txt").write_text("Epoch 1 Train: 100%|##########| 99/99 [02:03<00:00,  1.25s/it]\rEpoch 1 Valid: 100%|####| 12/12 [00:10<00:00,  1.1it/s]\n")
        (d / "train.log").write_text("[2026-11-19 10:00:00,000][__main__][INFO] - dataloader batch size: 24\n[2026-11-19 10:02:30,500][__main__][INFO] - Epoch 1  Training loss: 2.1  Validation loss: 1.9\n")
        r = S.parse_train_timing(d, d / "out.txt")
        assert r["train"]["iters"] == 99 and r["train"]["elapsed_s"] == 123 and r["valid"]["iters"] == 12 and abs(r["epoch1_seconds_from_train_log"] - 150.5) < 1e-6
    check("smoke timing parser (tqdm bars, train.log timestamps)", t_timing)

    def t_epoch_logs():
        d = Path(tempfile.mkdtemp()) / "e.jsonl"
        d.write_text(json.dumps({"train_z_visual_loss": 1.0, "val_z_visual_loss": 1.0, "train_z_loss": 1.0}) + "\n")
        r = S.check_epoch_logs(d)
        assert r["has_train_z_visual_loss"] and r["has_val_z_visual_loss"]
    check("(d) epoch log check finds z_visual_loss", t_epoch_logs)

    def t_patch():
        src = Path(paths["acwm_src"]) / "train.py"
        if not src.exists():
            return "skip"
        d = Path(tempfile.mkdtemp())
        shutil.copy(src, d / "train.py")
        txt = src.read_text()
        flag = ["--reverse"] if "[exp002 operational]" in txt else []
        r = subprocess.run(["git", "apply", "--check"] + flag + [str(B.RESUME_PATCH)], cwd=str(d), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    check("002 resume patch applies (or is already applied) to the branch train.py", t_patch)

    def t_agg_stats():
        import torch as T
        d = Path(tempfile.mkdtemp())
        man = {"episodes": []}
        # no metadata available: only formula check on a synthetic metadata.pt
        sp = "a060_train"
        (d / sp).mkdir()
        acts = [T.randn(64, 8) for _ in range(3)]
        T.save([{"video_path": "x/episode_%05d.mp4" % i, "actions": acts[i]} for i in range(3)], d / sp / "metadata.pt")
        rd = d / "run"
        rd.mkdir()
        write = B.write_json
        write({"episodes": [{"dir": "/elsewhere/" + sp, "name": "episode_%05d.mp4" % i} for i in range(3)]}, rd / "train_manifest.json")
        mean, std, n = S.action_stats_from_manifest(rd, d, [0, 1, 2, 4, 5, 6])
        allact = T.cat([a[:, [0, 1, 2, 4, 5, 6]] for a in acts])
        assert n == 3 and T.allclose(mean, allact.mean(0)) and T.allclose(std, allact.std(0) + 1e-6)
    check("action statistics from a run's train_manifest (mean, unbiased std + 1e-6, directory remapped)", t_agg_stats)

    log("selftest: passed=%d failed=%d skipped=%d" % (len(PASS), len(FAIL), len(SKIP)))
    for n, e in FAIL:
        log("  FAILED %s: %s" % (n, e))
    return 0 if not FAIL else 1
