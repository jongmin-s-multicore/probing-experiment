"""CPU selftest with toy data / a toy stand-in of the branch VWorldModel (synthetic; nothing here is a result). python run.py selftest
Design doc section 5 items: (a) zero-init equivalence, (b) cache path == live path build_z, (c) mask restriction, (d) z_phys independent of the rollout, (e) swap maps reproducible, (f) verdict boundaries;
plus: refusal of GPU stages without approval flags, slice / split / order logic, fine-tune loss == branch formula, resume determinism, cache reader, readout."""
from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from . import base as B
from .base import log

PASS, FAIL, SKIP = [], [], []
P_TOY, GRID_TOY = 4, 2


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


def make_toy(seed=0, pd=10, ad=10, repeat=1, A=30, P=P_TOY):
    """Stand-in of the branch VWorldModel (concat_dim 1) with the same formulas for encode / encode_obs / predict / replace_actions_from_z / loss (einops-free)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Enc(nn.Module):
        name = "dino_toy"
        emb_dim = 384
        patch_size = 16          # VWorldModel: encoder_image_size = (image_size // 16) * patch_size = image_size (identity resize at 32)

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 384)

        def forward(self, x):
            n = x.shape[0]
            x = torch.nn.functional.adaptive_avg_pool2d(x, (GRID_TOY, GRID_TOY)).reshape(n, 3, P).permute(0, 2, 1)
            return self.lin(x)

    class Pro(nn.Module):
        def __init__(self, in_chans, emb):
            super().__init__()
            self.patch_embed = nn.Conv1d(in_chans, emb, kernel_size=1, stride=1)

        def forward(self, x):
            return self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1)

    class Pred(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.pos_embedding = nn.Parameter(torch.randn(1, P, dim))
            self.l1 = nn.Linear(dim, dim)
            self.l2 = nn.Linear(dim, dim)

        def forward(self, x):
            x = x + self.pos_embedding[:, :x.shape[1]]
            h = torch.relu(self.l1(x)) + x.mean(1, keepdim=True)
            return self.l2(h)

    class VWM(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.proprio_encoder, self.action_encoder = Enc(), Pro(1, pd), Pro(A, ad)
            self.predictor = Pred(384 + pd * repeat + ad * repeat)
            self.num_proprio_repeat = self.num_action_repeat = repeat
            self.proprio_dim, self.action_dim = pd * repeat, ad * repeat
            self.num_hist = self.num_pred = 1

        def encode_obs(self, obs):
            v = obs["visual"]
            b = v.shape[0]
            e = self.encoder(v.reshape(-1, *v.shape[2:]))
            return {"visual": e.reshape(b, -1, *e.shape[1:]), "proprio": self.proprio_encoder(obs["proprio"])}

        def encode_act(self, a):
            return self.action_encoder(a)

        def encode_proprio(self, p):
            return self.proprio_encoder(p)

        def encode(self, obs, act):
            d = self.encode_obs(obs)
            ae = self.encode_act(act)
            Pn = d["visual"].shape[2]
            pt = d["proprio"].unsqueeze(2).expand(-1, -1, Pn, -1).repeat(1, 1, 1, self.num_proprio_repeat)
            at = ae.unsqueeze(2).expand(-1, -1, Pn, -1).repeat(1, 1, 1, self.num_action_repeat)
            return torch.cat([d["visual"], pt, at], dim=3)

        def predict(self, z):
            T = z.shape[1]
            out = self.predictor(z.reshape(z.shape[0], T * z.shape[2], z.shape[3]))
            return out.reshape(z.shape[0], T, z.shape[2], z.shape[3])

        def replace_actions_from_z(self, z, act):
            ae = self.encode_act(act)
            z[..., -self.action_dim:] = ae.unsqueeze(2).expand(-1, -1, z.shape[2], -1).repeat(1, 1, 1, self.num_action_repeat)
            return z

        def ref_losses(self, obs, act):
            """VWorldModel.forward z losses, branch formulas (concat_dim 1)."""
            mse = torch.nn.functional.mse_loss
            z = self.encode(obs, act)
            zp = self.predict(z[:, :1])
            zt = z[:, 1:]
            return (mse(zp[..., :-self.action_dim], zt[..., :-self.action_dim].detach()),
                    mse(zp[..., :-(self.proprio_dim + self.action_dim)], zt[..., :-(self.proprio_dim + self.action_dim)].detach()))
    m = VWM()
    m.eval()
    return m


def toy_query(cfg, seed=1):
    from . import query as Q
    qc = dict(cfg["query"])
    qc["grid"] = GRID_TOY
    return Q.make_query_module(qc, seed)


def run(cfg, cfg2):
    import torch
    from . import evalcore as EC, data as D, query as Q, verdict as V, finetune as FT, stages as S
    levels = cfg["data"]["levels"]
    strata = cfg["data"]["strata"]

    def t_cfg():
        for n, ok, d in B.consistency_checks(cfg, cfg2):
            assert ok, n
    check("config consistency", t_cfg)

    # ---------------------------------------------------------------- (a) zero-init equivalence
    def t_a_equiv():
        m = make_toy()
        for arm in ("Q", "Q-obj"):
            q = toy_query(cfg, 5)
            assert q.out.weight.detach().abs().sum().item() == 0.0 and q.out.bias.detach().abs().sum().item() == 0.0
            torch.manual_seed(3)
            vis = torch.randn(3, 2, P_TOY, 384)
            acts = torch.randn(3, 2, 30)
            keep = torch.tensor([[True, False, True, False]] * 3) if arm == "Q-obj" else None
            add = q(torch.randn(3, P_TOY, 384), keep)
            assert add.detach().abs().max().item() == 0.0
            z_q = EC.build_z(m, vis, acts, add)
            z_b = EC.build_z(m, vis, acts, None)
            assert torch.equal(z_q, z_b)
            assert (m.predict(z_q[:, :1]) - m.predict(z_b[:, :1])).detach().abs().max().item() < 1e-6
        # evaluation: Ek with a zero-init query == N-ft Ek (no addition)
        E = 5
        tok = torch.randn(E, 13, P_TOY, 384).numpy()
        ac = torch.randn(E, 13, 30).numpy()
        q = toy_query(cfg, 6)
        z0 = EC.compute_z_phys(q, tok[:, 0], None)
        e_q = EC.evaluate_mode(m, q, tok, ac, z0, batch=2, device=torch.device("cpu"))
        e_n = EC.evaluate_mode(m, None, tok, ac, None, batch=3, device=torch.device("cpu"))
        assert np.abs(e_q - e_n).max() < 1e-6 and np.all(np.isfinite(e_n))
    check("(a) zero-init: Q and Q-obj at 0 steps give the base output (max abs diff < 1e-6, z_pred and E_k)", t_a_equiv)

    def t_a_grad():
        m = make_toy()
        q = toy_query(cfg, 7)
        t = cfg["train"]
        for p in m.parameters():
            p.requires_grad_(False)
        for part in FT.trainable_parts(m).values():
            for p in part.parameters():
                p.requires_grad_(True)
        torch.manual_seed(4)
        batch = {"vis": torch.randn(4, 2, P_TOY, 384).numpy(), "vis0": torch.randn(4, P_TOY, 384).numpy(), "acts": torch.randn(4, 2, 30).numpy(), "keep": np.ones((4, P_TOY), bool)}
        zl, _, _ = FT.forward_loss(m, q, batch, torch.device("cpu"), True)
        zl.backward()
        assert float(q.out.weight.grad.abs().sum()) > 0 and float(q.out.bias.grad.abs().sum()) > 0, "output layer must receive gradient at step 0"
        assert float(q.queries.grad.abs().sum()) == 0.0, "upstream gets zero gradient while the output layer is zero (expected)"
        opt = FT.make_optimizer(m, q, t)
        assert [g["lr"] for g in opt.param_groups] == [5e-5, 5e-4, 5e-4, 1e-4] and opt.param_groups[3]["weight_decay"] == 0.01
        opt.step()
        assert q.out.weight.detach().abs().sum().item() > 0
    check("(a) step-0 gradient reaches the zero-init output layer only; optimizer groups lr 5e-5 / 5e-4 x2 / 1e-4, query wd 0.01", t_a_grad)

    # ---------------------------------------------------------------- (b) cache path == live path
    def t_b_live():
        for rep in (1, 2):
            m = make_toy(repeat=rep)
            torch.manual_seed(2)
            img = torch.randn(3, 13, 3, 4, 4)
            acts = torch.randn(3, 13, 30)
            obs = {"visual": img, "proprio": torch.zeros(3, 13, 1)}
            delta = torch.randn(3, 10)
            z_live = m.encode(obs, acts)
            tok = m.encode_obs(obs)["visual"]
            assert torch.allclose(EC.build_z(m, tok, acts, None), z_live, atol=1e-6)
            lo, hi = EC.slot_bounds(m)
            z_live2 = z_live.clone()
            z_live2[..., lo:hi] = z_live[..., lo:hi] + delta[:, None, None, :].repeat(1, 1, 1, rep)[:, :1].expand(-1, 13, P_TOY, -1)
            assert torch.allclose(EC.build_z(m, tok, acts, delta), z_live2, atol=1e-6)
            z = z_live[:, :1].clone()
            emb = torch.randn(3, 10)
            EC.set_slot(m, z, emb)
            assert torch.equal(z[..., :384], z_live[:, :1, ..., :384]) and torch.equal(z[..., hi:], z_live[:, :1, ..., hi:])
            assert torch.allclose(z[..., lo:hi], emb[:, None, None, :].repeat(1, 1, P_TOY, rep))
    check("(b) cache-token path build_z == live encode (+ delta added to the proprio channels, repeat 1 and 2); set_slot touches only the proprio channels", t_b_live)

    def t_b_branch():
        sys.path.insert(0, str(B.resolve_paths(cfg)["acwm_src"]))
        try:
            from models.visual_world_model import VWorldModel
        except Exception as e:
            log("branch VWorldModel not importable (%r)" % (e,))
            return "skip"
        m0 = make_toy()
        real = VWorldModel(image_size=32, num_hist=1, num_pred=1, encoder=m0.encoder, proprio_encoder=m0.proprio_encoder, action_encoder=m0.action_encoder, decoder=None, predictor=m0.predictor,
                           proprio_dim=10, action_dim=10, concat_dim=1, num_action_repeat=1, num_proprio_repeat=1, train_encoder=False, train_predictor=True, train_decoder=False)
        img = torch.randn(2, 2, 3, 32, 32)
        acts = torch.randn(2, 2, 30)
        obs = {"visual": img, "proprio": torch.zeros(2, 2, 1)}
        tok = real.encode_obs(obs)["visual"]
        assert torch.allclose(EC.build_z(real, tok, acts, None), real.encode(obs, acts), atol=1e-6)
        _, _, _, _, lc = real(obs, acts)
        zl, zv, _ = FT.forward_loss(real, None, {"vis": tok.detach().numpy(), "acts": acts.numpy()}, torch.device("cpu"), False)
        assert abs(zl.detach().item() - lc["z_loss"].detach().item()) < 1e-6 and abs(zv.detach().item() - lc["z_visual_loss"].detach().item()) < 1e-6
    check("(b) real branch VWorldModel: build_z == encode, fine-tune loss == forward z_loss / z_visual_loss", t_b_branch)

    def t_b_loss():
        m = make_toy()
        torch.manual_seed(8)
        img = torch.randn(3, 2, 3, 4, 4)
        acts = torch.randn(3, 2, 30)
        obs = {"visual": img, "proprio": torch.zeros(3, 2, 1)}
        tok = m.encode_obs(obs)["visual"].detach()
        zl, zv, zp = FT.forward_loss(m, None, {"vis": tok.numpy(), "acts": acts.numpy()}, torch.device("cpu"), False)
        rl, rv = m.ref_losses(obs, acts)
        assert abs(zl.detach().item() - rl.detach().item()) < 1e-6 and abs(zv.detach().item() - rv.detach().item()) < 1e-6 and zp.detach().item() >= 0
    check("fine-tune N-ft loss == branch-formula z_loss / z_visual_loss (toy stand-in)", t_b_loss)

    # ---------------------------------------------------------------- (c) mask restriction
    def t_c_mask():
        q = toy_query(cfg, 9)
        for p in q.out.parameters():
            torch.nn.init.normal_(p, std=0.5)                       # non-zero projection, otherwise z_phys changes could be hidden in the output
        q.eval()
        torch.manual_seed(1)
        tok = torch.randn(3, P_TOY, 384)
        keep = torch.tensor([[True, True, False, False], [False, True, False, True], [True, True, True, True]])
        z1 = q.z_phys(tok, keep)
        tok2 = tok.clone()
        tok2[0, 2:] = torch.randn(2, 384) * 50
        tok2[1, [0, 2]] = torch.randn(2, 384) * 50
        z2 = q.z_phys(tok2, keep)
        assert (z1 - z2).detach().abs().max().item() < 1e-6, "tokens outside the mask changed z_phys"
        z3 = q.z_phys(tok2, None)
        assert (z1[:2] - z3[:2]).detach().abs().max().item() > 1e-3, "without the mask the same change must matter (Q arm sees all patches)"
        assert (q(tok, keep) - q.out(z1)).detach().abs().max().item() < 1e-6
    check("(c) mask restriction: Q-obj z_phys unchanged when masked-out patch tokens change; Q (no mask) responds", t_c_mask)

    def t_c_cov():
        m = np.zeros((224, 224), bool)
        m[0:16, 0:16] = True                       # patch 0 fully covered
        m[0:16, 16:20] = True                      # patch 1: 4/16 = 0.25
        m[0:16, 32:35] = True                      # patch 2: 3/16 < 0.25
        cov = Q.mask_to_coverage(m, 14)
        assert cov.shape == (196,) and abs(cov[0] - 1.0) < 1e-6 and abs(cov[1] - 0.25) < 1e-6 and abs(cov[2] - 3 / 16) < 1e-6 and cov[3:].sum() == 0
        keep, ne = Q.patch_mask_from_coverage(np.stack([cov, np.zeros(196, np.float32)]), 0.25)
        assert keep[0].tolist() == [True, True] + [False] * 194 and ne == 1 and keep[1].all()
        c2 = Q.frame0_coverage(np.zeros((224, 224, 3), np.uint8), lambda rgb, mc: np.ones(rgb.shape[:2], bool), {})
        assert np.allclose(c2, 1.0)
    check("(c) coverage: 224->14x14 average pool, threshold >= 0.25 (inclusive), empty mask falls back to all patches and is counted", t_c_cov)

    # ---------------------------------------------------------------- (d) z_phys independent of the rollout
    def t_d_indep():
        m = make_toy()
        q = toy_query(cfg, 11)
        for p in q.out.parameters():
            torch.nn.init.normal_(p, std=0.5)
        q.eval()
        E = 4
        torch.manual_seed(6)
        tok = torch.randn(E, 13, P_TOY, 384).numpy()
        ac = torch.randn(E, 13, 30).numpy()
        zp = EC.compute_z_phys(q, tok[:, 0], None)
        calls = {"z": 0}
        orig = q.z_phys

        def counted(*a, **k):
            calls["z"] += 1
            return orig(*a, **k)
        q.z_phys = counted
        seen = []

        def pred(z):
            seen.append(z.clone())
            return torch.randn_like(z) * 3.0                     # garbage predictions, including the proprio slot
        EC.evaluate_mode(m, q, tok, ac, zp, batch=4, device=torch.device("cpu"), predict=pred)
        assert calls["z"] == 0, "z_phys must not be recomputed inside the rollout"
        lo, hi = EC.slot_bounds(m)
        add = q.out(torch.as_tensor(zp))
        want = (m.encode_proprio(torch.zeros(E, 1, 1))[:, 0] + add)[:, None, :].expand(-1, P_TOY, -1)
        assert len(seen) == 12
        for k, z in enumerate(seen):
            assert torch.allclose(z[:, 0, :, lo:hi], want, atol=1e-6), "proprio slot at step %d is not the fixed embedding" % (k + 1)
        # z_phys comes from the REAL frame 0 only: changing frames 1.. of the tokens does not change it
        tok2 = tok.copy()
        tok2[:, 1:] = 9.0
        assert np.array_equal(EC.compute_z_phys(q, tok2[:, 0], None), zp)
        # N-ft: slot is proprio_encoder(0) every step
        seen.clear()
        EC.evaluate_mode(m, None, tok, ac, None, batch=4, device=torch.device("cpu"), predict=pred)
        w0 = m.encode_proprio(torch.zeros(E, 1, 1))[:, 0][:, None, :].expand(-1, P_TOY, -1)
        assert all(torch.allclose(z[:, 0, :, lo:hi], w0, atol=1e-6) for z in seen)
    check("(d) rollout: z_phys computed once from real frame 0, slot re-set to the same embedding at all 12 steps (garbage predictor), N-ft slot = proprio_encoder(0)", t_d_indep)

    def t_d_perfect():
        m = make_toy()
        E, P = 3, P_TOY
        torch.manual_seed(2)
        tok = torch.randn(E, 13, P, 384)
        ac = torch.randn(E, 13, 30)
        cnt = {"k": 0}

        def pred(z):
            k = cnt["k"]
            cnt["k"] += 1
            return torch.cat([tok[:, k + 1:k + 2], torch.zeros(E, 1, P, 20)], -1)
        ek = EC.evaluate_mode(m, None, tok.numpy(), ac.numpy(), None, batch=3, device=torch.device("cpu"), predict=pred)
        assert ek.shape == (E, 12) and np.abs(ek).max() < 1e-12
        copy_pred = tok[:, :1].expand(-1, 12, -1, -1)
        ec, _ = EC.e_curve(copy_pred, tok)
        assert torch.allclose(ec, torch.ones_like(ec))
    check("E_k: perfect predictor gives 0, copy predictor gives 1 (018 e_curve), shape (E,12)", t_d_perfect)

    # ---------------------------------------------------------------- (e) swap maps
    def t_e_swap():
        n = 6
        lv = [l for l in levels for _ in range(n)]
        rk = [i for _ in levels for i in range(n)]
        mm = B.mixed_level_map(levels, cfg["eval"]["swap_cross_level"]["seed"])
        assert mm == B.mixed_level_map(levels, 18001) and all(mm[l] != l for l in levels) and sorted(mm.values()) == sorted(levels)
        from exp018 import base as B18
        assert mm == B18.mixed_level_map(levels, 18001), "must be the 018 derangement"
        cross = EC.swap_index_cross(lv, rk, levels, mm)
        within = EC.swap_index_within(lv, rk, 1)
        assert np.array_equal(cross, EC.swap_index_cross(lv, rk, levels, B.mixed_level_map(levels, 18001)))
        for i in range(len(lv)):
            assert lv[cross[i]] == mm[lv[i]] and rk[cross[i]] == rk[i]
            assert lv[within[i]] == lv[i] and rk[within[i]] == (rk[i] + 1) % n and within[i] != i
        z = np.random.RandomState(0).randn(len(lv), 16).astype(np.float32)
        assert np.array_equal(EC.mode_z(z, "swap_cross_level", cross, within), z[cross]) and np.array_equal(EC.mode_z(z, "swap_within_level", cross, within), z[within])
        fx = EC.mode_z(z, "fixed_train_mean", train_mean=np.ones(16))
        assert fx.shape == z.shape and np.all(fx == 1.0) and np.array_equal(EC.mode_z(z, "main"), z)
    check("(e) swap maps: seed-18001 derangement == 018, same rank in the assigned level; within-level cyclic shift 1; fixed mean; reproducible", t_e_swap)

    # ---------------------------------------------------------------- (f) verdict
    rows_level = np.array([l for l in levels for _ in range(6)])
    E = len(rows_level)
    crit = copy.deepcopy(cfg["criteria"])
    crit["bootstrap"]["n"] = 200

    def mk(base_val=1.0, r_q=-0.10, r_qo=-0.12, cross_frac=0.8, within_frac=0.1, noise=0.0, seeds=(0, 1, 2), r_q_seed=None, r1_q=None):
        rng = np.random.RandomState(0)
        Ek = {"N-ft": {}, "Q": {}, "Q-obj": {}}
        for s in seeds:
            nz = rng.randn(E, 1) * noise
            n = np.full((E, 12), base_val) + nz
            rq = r_q if r_q_seed is None else r_q_seed[s]
            q = n * (1 + rq)
            if r1_q is not None:
                q[:, 0] = n[:, 0] * (1 + r1_q)
            gain = (n - q)
            Ek["N-ft"][s] = {"main": n}
            Ek["Q"][s] = {"main": q, "swap_cross_level": q + cross_frac * gain, "swap_within_level": q + within_frac * cross_frac * gain}
            Ek["Q-obj"][s] = {"main": n * (1 + r_qo)}
        return Ek

    def t_f_verdict():
        v = V.verdict(mk(), rows_level, levels, crit)
        assert v["status"] == "evaluated" and v["interpretation"] is None
        assert v["H023-a"]["met"] and v["H023-b"]["met"] and v["H023-c"]["met"] and v["H023-e1"]["met"]
        assert v["labels"]["falsification_branch"] == "a_met_b_met"
        # a fails: r_Q = -0.04
        v = V.verdict(mk(r_q=-0.04), rows_level, levels, crit)
        assert not v["H023-a"]["met"] and v["H023-b"]["status"] == "not_evaluated_a_not_met" and v["labels"]["H023-b"] == "not_evaluated" and v["labels"]["falsification_branch"] == "a_not_met"
        # exact boundary r_Q = -0.05 passes (<=), -0.0499 fails
        assert V.verdict(mk(r_q=-0.05), rows_level, levels, crit)["H023-a"]["met"]
        assert not V.verdict(mk(r_q=-0.0499), rows_level, levels, crit)["H023-a"]["met"]
        # one seed misses: 2 of 3
        v = V.verdict(mk(r_q=-0.10, r_q_seed={0: -0.10, 1: -0.10, 2: -0.049}), rows_level, levels, crit)
        assert not v["H023-a"]["met"] and v["H023-a"]["n_seeds_pass"] == 2
        # pooled CI upper >= 0 although every seed point passes (noisy per-episode effect)
        rng = np.random.RandomState(5)
        Ek = mk()
        for s in (0, 1, 2):
            n = Ek["N-ft"][s]["main"]
            eff = np.where(rng.rand(E, 1) < 0.5, -0.9, 0.7)                    # huge per-episode effect noise, mean about -0.1
            Ek["Q"][s]["main"] = n * (1 + eff - eff.mean() - 0.06)
        v = V.verdict(Ek, rows_level, levels, crit)
        assert all(v["H023-a"]["per_seed_pass"].values()) and v["H023-a"]["pooled_ci95"][1] >= 0 and not v["H023-a"]["met"]
        # b: cross-level increase at 0.5 x gain passes (>=), below fails; within >= half of cross fails
        assert V.verdict(mk(cross_frac=0.5), rows_level, levels, crit)["H023-b"]["met"]
        assert not V.verdict(mk(cross_frac=0.49), rows_level, levels, crit)["H023-b"]["met"]
        assert not V.verdict(mk(within_frac=0.5), rows_level, levels, crit)["H023-b"]["met"]
        assert V.verdict(mk(within_frac=0.49), rows_level, levels, crit)["H023-b"]["met"]
        # c: r_Qobj - r_Q = -0.02 passes, -0.019 fails
        assert V.verdict(mk(r_q=-0.10, r_qo=-0.12), rows_level, levels, crit)["H023-c"]["met"]
        assert not V.verdict(mk(r_q=-0.10, r_qo=-0.119), rows_level, levels, crit)["H023-c"]["met"]
        # e1 is separate from a
        v = V.verdict(mk(r_q=-0.10, r1_q=-0.01), rows_level, levels, crit)
        assert v["H023-a"]["met"] and not v["H023-e1"]["met"]
        # not evaluable: 2 seeds, missing mode
        assert V.verdict(mk(seeds=(0, 1)), rows_level, levels, crit, seeds=[0, 1])["status"] == "not_evaluable"
        Ek = mk()
        del Ek["Q"][2]["swap_cross_level"]
        assert V.verdict(Ek, rows_level, levels, crit)["status"] == "not_evaluable"
    check("(f) verdict: a / b / c / e1 boundaries (<= inclusive, >= 0.5 gain, < 0.5 cross), per-seed 3/3, pooled CI, not_evaluable, interpretation None", t_f_verdict)

    def t_f_boot():
        Ek = mk(noise=0.05)
        v1 = V.verdict(Ek, rows_level, levels, crit)
        v2 = V.verdict(Ek, rows_level, levels, crit)
        assert v1["H023-a"]["pooled_ci95"] == v2["H023-a"]["pooled_ci95"]
        c2 = copy.deepcopy(crit)
        c2["bootstrap"]["seed"] = 1
        assert V.verdict(Ek, rows_level, levels, c2)["H023-a"]["pooled_ci95"] != v1["H023-a"]["pooled_ci95"]
        b = V.Boot(rows_level, levels, 50, 20231201)
        q = b.quantity(np.arange(E, dtype=float))
        assert abs(q[0] - np.mean([np.arange(E)[rows_level == l].mean() for l in levels])) < 1e-12 and q.shape == (51,)
        # stratified: every replicate draws only rows of the level
        assert all(set(d.ravel()) <= set(np.where(rows_level == l)[0]) for d, l in zip(b.draw, levels))
    check("bootstrap: seed 20231201 reproducible, level-stratified, same rows for every arm", t_f_boot)

    # ---------------------------------------------------------------- refusal without approval
    def t_refusal():
        cfg_u = copy.deepcopy(cfg)                      # the committed config may be approved (GPU runs); the refusal logic is tested on an unapproved copy
        cfg_u["approved"]["gpu_smoke"] = False
        cfg_u["approved"]["gpu_main"] = False
        assert B.approval_problem(cfg_u, "train", False) is not None and B.approval_problem(cfg_u, "train", True) is not None
        assert B.approval_problem(cfg_u, "manifest", False) is None and B.approval_problem(cfg_u, "aggregate", False) is None
        c2 = copy.deepcopy(cfg_u)
        c2["approved"]["gpu_smoke"] = True
        assert B.approval_problem(c2, "evaluate", True) is None and B.approval_problem(c2, "evaluate", False) is not None
        c2["approved"]["gpu_main"] = True
        assert B.approval_problem(c2, "cache", False) is None
        c3 = copy.deepcopy(cfg_u)
        c3["approved"]["gpu_main"] = "yes"
        assert B.approval_problem(c3, "train", False) is not None, "only literal true counts"
        import yaml
        cfg_file = Path(tempfile.mkdtemp()) / "config_unapproved.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg_u))
        run_py = B.EXP_DIR / "run.py"
        for args, flag in ((["train", "--arm", "Q", "--seed", "0"], "gpu_main"), (["train", "--arm", "Q", "--seed", "0", "--smoke"], "gpu_smoke"), (["cache", "--kind", "train", "--dry-run"], "gpu_main"), (["cache", "--kind", "eval"], "gpu_main"),
                           (["evaluate", "--arm", "N-ft", "--seed", "1", "--smoke"], "gpu_smoke")):
            r = subprocess.run([sys.executable, str(run_py), "--config", str(cfg_file)] + args, capture_output=True, text=True, timeout=300)
            assert r.returncode == B.EXIT_PREFLIGHT, (args, r.returncode, r.stderr[-300:])
            assert "approved.%s" % flag in r.stderr and "refused" in r.stderr, (args, r.stderr[-300:])
    check("run.py refuses train / cache / evaluate (main and smoke) without approved flags (tested on an unapproved copy of the config): exit 4, message names the flag", t_refusal)

    # ---------------------------------------------------------------- data logic
    def t_slices():
        T = [60, 61, 3, 20]
        sl = D.enumerate_slices(T, 2, 5)
        assert len(sl) == (60 - 10 + 1) + (61 - 10 + 1) + 0 + (20 - 10 + 1)
        assert (sl[:, 2] - sl[:, 1] == 10).all() and sl[0].tolist() == [0, 0, 10] and sl[50].tolist() == [0, 50, 60]
        n = len(sl)
        spe = D.steps_per_epoch(n, 24)
        seen = np.concatenate([D.batch_slice_ids(s, n, 24, spe, 1, 0) for s in range(spe)])
        assert len(seen) == n and sorted(seen.tolist()) == list(range(n)), "one epoch covers every slice once (last batch partial)"
        e2 = np.concatenate([D.batch_slice_ids(spe + s, n, 24, spe, 1, 0) for s in range(spe)])
        assert not np.array_equal(seen, e2) and sorted(e2.tolist()) == list(range(n))
        assert np.array_equal(seen, np.concatenate([D.batch_slice_ids(s, n, 24, spe, 1, 0) for s in range(spe)]))
        other = np.concatenate([D.batch_slice_ids(s, n, 24, spe, 2, 0) for s in range(spe)])
        assert not np.array_equal(seen, other)
        assert D.steps_per_epoch(1857 * 24, 24) == 1857 and D.steps_per_epoch(1857 * 24 - 23, 24) == 1857 and D.steps_per_epoch(1857 * 24 + 1, 24) == 1858
    check("slices: window (start, start+10) per the branch rule, epoch order covers each slice once, same for all arms of a seed, differs by seed/epoch", t_slices)

    def t_split_branch():
        a, b = D.split_indices(900, 0.9, 42)
        assert len(a) == 810 and len(b) == 90 and sorted(a + b) == list(range(900)) and a == D.split_indices(900, 0.9, 42)[0]
        sys.path.insert(0, str(B.resolve_paths(cfg)["acwm_src"]))
        try:
            from datasets.traj_dset import split_traj_datasets, TrajSlicerDataset  # noqa: F401
        except Exception as e:
            log("branch datasets not importable (%r)" % (e,))
            return "skip"
        import torch as T

        class Toy:
            def __len__(self):
                return 900

            def __getitem__(self, i):
                return i

            def get_seq_length(self, i):
                return 60
        tr, va = split_traj_datasets(Toy(), train_fraction=0.9, random_seed=42)
        assert list(tr.indices) == a and list(va.indices) == b
    check("split_indices == branch split_traj_datasets (0.9 / seed 42; skipped when the branch import fails)", t_split_branch)

    def t_cache_reader():
        d = Path(tempfile.mkdtemp())
        N, F = 3, 30
        rng = np.random.RandomState(0)
        tok = rng.randn(N, F, P_TOY, 384).astype(np.float16)
        np.save(d / "tokens.npy", tok)
        n_obs = np.array([30, 28, 30])
        n_act = np.array([29, 27, 29])
        acts = rng.randn(N, 29, 6).astype(np.float32)
        np.save(d / "n_obs.npy", n_obs), np.save(d / "n_act.npy", n_act), np.save(d / "actions_raw.npy", acts)
        mean, std = rng.randn(6).astype(np.float32), (rng.rand(6) + 0.5).astype(np.float32)
        np.savez(d / "action_stats.npz", mean=mean, std=std)
        np.save(d / "cov0.npy", rng.rand(N, P_TOY).astype(np.float32))
        B.write_json([{"name": "a"}] * N, d / "episodes.json")
        B.write_json({"encoder_fingerprint": "x"}, d / "meta.json")
        try:
            D.TrainCache(d)
            raise RuntimeError("DONE missing accepted")
        except FileNotFoundError:
            pass
        (d / "DONE").write_text("ok")
        c = D.TrainCache(d)
        assert len(c) == (29 - 10 + 1) + (27 - 10 + 1) + (29 - 10 + 1)
        ids = np.array([0, 25, 40])
        b = c.batch(ids)
        for j, i in enumerate(ids):
            r, s, e = c.slices[i]
            assert np.allclose(b["vis"][j, 0], tok[r, s].astype(np.float32)) and np.allclose(b["vis"][j, 1], tok[r, s + 5].astype(np.float32)) and np.allclose(b["vis0"][j], tok[r, 0].astype(np.float32))
            want = ((acts[r, s:e] - mean) / std).reshape(2, 30)
            assert np.allclose(b["acts"][j], want, atol=1e-6)
        assert b["vis"].shape == (3, 2, P_TOY, 384) and b["acts"].shape == (3, 2, 30) and b["cov"].shape == (3, P_TOY)
        ar, n = D.raw_action_pad([np.ones((5, 6)), np.ones((7, 6))])
        assert ar.shape == (2, 7, 6) and n.tolist() == [5, 7] and ar[0, 5:].sum() == 0
        m, s = D.action_stats([np.arange(12, dtype=np.float32).reshape(6, 2), np.arange(12, dtype=np.float32).reshape(6, 2) + 1])
        allv = np.concatenate([np.arange(12).reshape(6, 2), np.arange(12).reshape(6, 2) + 1]).astype(np.float64)
        assert np.allclose(m, allv.mean(0)) and np.allclose(s, allv.std(0, ddof=1) + 1e-6, atol=1e-5)
    check("TrainCache reader: frames (s, s+5), frame-0 tokens, normalized grouped actions (30), DONE required; padding and unbiased action stats", t_cache_reader)

    # ---------------------------------------------------------------- resume determinism
    def t_resume():
        class _C:
            def __init__(self):
                rng = np.random.RandomState(0)
                self.tok = rng.randn(64, P_TOY, 384).astype(np.float32)
                self.acts = rng.randn(64, 2, 30).astype(np.float32)

            def get(self, step):
                ids = np.random.RandomState(100 + step).randint(0, 63, size=6)
                return {"vis": np.stack([self.tok[ids], self.tok[ids + 1]], 1), "vis0": self.tok[ids], "acts": self.acts[ids], "keep": np.ones((6, P_TOY), bool)}
        data = _C()
        t = dict(cfg["train"])
        t.update({"ckpt_every": 3, "log_every": 2})
        out = {}
        for tag in ("straight", "resumed"):
            m = make_toy(seed=0)
            q = toy_query(cfg, 3)
            ck = Path(tempfile.mkdtemp()) / "ck.pt"
            if tag == "straight":
                FT.run_finetune(m, q, data.get, 8, t, ck, torch.device("cpu"), use_mask=True, log=lambda *a: None)
            else:
                FT.run_finetune(m, q, data.get, 8, t, ck, torch.device("cpu"), use_mask=True, log=lambda *a: None, stop_after=6)
                m = make_toy(seed=0)
                q = toy_query(cfg, 3)
                _, last = FT.run_finetune(m, q, data.get, 8, t, ck, torch.device("cpu"), use_mask=True, log=lambda *a: None)
                assert last == 8
            out[tag] = [p.detach().clone() for p in list(m.predictor.parameters()) + list(m.proprio_encoder.parameters()) + list(q.parameters())]
        assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(out["straight"], out["resumed"]))
        assert float(out["straight"][-1].abs().sum()) > 0 and any(float((a - c).abs().max()) > 0 for a, c in zip(out["straight"], [p.detach() for p in make_toy(seed=0).predictor.parameters()]))
    check("fine-tune resume: 6 steps + resume to 8 == 8 straight steps (parameters equal), parameters changed by training", t_resume)

    def t_frozen():
        m = make_toy()
        q = toy_query(cfg, 3)
        enc0 = [p.detach().clone() for p in m.encoder.parameters()]
        data = {"vis": np.random.randn(4, 2, P_TOY, 384).astype(np.float32), "vis0": np.random.randn(4, P_TOY, 384).astype(np.float32), "acts": np.random.randn(4, 2, 30).astype(np.float32), "keep": np.ones((4, P_TOY), bool)}
        t = dict(cfg["train"])
        t.update({"ckpt_every": 100, "log_every": 100})
        FT.run_finetune(m, q, lambda s: data, 3, t, None, torch.device("cpu"), use_mask=False, log=lambda *a: None)
        assert all(torch.equal(a, b) for a, b in zip(enc0, m.encoder.parameters())), "encoder must stay frozen"
        assert not any(p.requires_grad for p in m.encoder.parameters())
        assert all(p.requires_grad for p in m.predictor.parameters())
    check("encoder stays frozen; predictor / action_encoder / proprio_encoder / query train", t_frozen)

    # ---------------------------------------------------------------- readout, summaries, attempts
    def t_readout():
        rng = np.random.RandomState(0)
        lv = [l for l in levels for _ in range(20)]
        y = np.array([np.log(cfg2["data_impl"]["area_ratio"][l]) for l in lv])
        X = np.stack([y * 2 + rng.randn(len(y)) * 0.05, rng.randn(len(y)), rng.randn(len(y))], 1)
        r = EC.lolo_readout(X, y, lv, levels, 1.0)
        assert r["r2_pooled"] > 0.9 and set(r["mae_by_level"]) == set(levels)
        Xn = rng.randn(len(y), 3)
        assert EC.lolo_readout(Xn, y, lv, levels, 1.0)["r2_pooled"] < 0.3
    check("readout: leave-one-level-out ridge recovers a linear signal, not noise", t_readout)

    def t_summ():
        lv = [l for l in levels for _ in range(3)]
        Ek = np.tile(np.linspace(0.1, 1.2, 12), (len(lv), 1))
        s = EC.summarize_ek(Ek, lv, levels, strata)
        assert abs(s["E12_9"] - 1.2) < 1e-12 and abs(s["E1_9"] - 0.1) < 1e-12 and set(s["E12_by_stratum"]) == {"trained", "interp", "extrap"} and len(s["Ek_9"]) == 12
    check("summaries: E12_9 / E1_9 equal-weight over 9 levels, strata", t_summ)

    def t_attempts():
        d = Path(tempfile.mkdtemp())
        paths = {"results_dir": d}
        from exp002.common import attempts_record
        for _ in range(3):
            attempts_record(paths, "stage:train:Q_s0", False)
        try:
            S.attempts_check(cfg, paths, "stage:train:Q_s0")
        except RuntimeError:
            attempts_record(paths, "stage:train:Q_s0", True)
            assert S.attempts_check(cfg, paths, "stage:train:Q_s0") == 0
            return
        raise AssertionError("third failure did not stop the stage")
    check("attempts: a stage that failed 3 times is stopped (CLAUDE.md), success resets", t_attempts)

    def t_evaluate_arm():
        m = make_toy()
        rows = [{"level": l, "rank_in_level": i, "role": "x"} for l in levels for i in range(3)]
        Eo = len(rows)
        rng = np.random.RandomState(0)
        cache = {"tokens": rng.randn(Eo, 13, P_TOY, 384).astype(np.float32), "cov0": rng.rand(Eo, P_TOY).astype(np.float32), "rows": rows}
        acts = rng.randn(Eo, 13, 30).astype(np.float32)
        dev = torch.device("cpu")
        res = {}
        for arm in cfg["arms"]:
            q = None if arm == "N-ft" else toy_query(cfg, 4)
            if q is not None:
                for p in q.out.parameters():
                    torch.nn.init.normal_(p, std=0.3)
            zm = None if q is None else np.zeros(16, np.float32)
            summ, arrs = S.evaluate_arm(cfg, cfg2, m, q, arm, cache, acts, zm, dev, tag=arm)
            assert list(summ["modes"]) == cfg["eval"]["modes_" + arm]
            assert arrs["main__Ek"].shape == (Eo, 12) and "frame0_mean_patch_token" in summ["readout"] and (("z_phys" in summ["readout"]) == (arm != "N-ft"))
            res[arm] = (summ, arrs)
        sq = res["Q"][0]["modes"]
        assert abs(sq["main"]["E12_9"] - sq["swap_cross_level"]["E12_9"]) > 1e-9 and abs(sq["main"]["E12_9"] - sq["fixed_train_mean"]["E12_9"]) > 1e-9
        assert "eval_mask_empty_episodes" in res["Q-obj"][0] and res["Q"][1]["z_phys"].shape == (Eo, 16)
    check("evaluate_arm (toy): modes per arm, per-episode E_k (E,12), z_phys saved, readouts, swap modes change E12", t_evaluate_arm)

    def t_stage_integration():
        """run_train -> run_evaluate -> run_aggregate on a toy base model and fake caches (monkeypatched model loader); exercises the stage glue without GPU / hydra."""
        import argparse
        import torch
        import exp002.data as D2
        import exp018.stages as S18
        from exp002 import model_io as M
        tmp = Path(tempfile.mkdtemp())
        paths = {"exp": tmp / "exp", "logs": tmp / "logs", "results_dir": tmp / "results", "acwm_src": Path("/nonexistent"), "data_root": tmp / "data", "train_base": tmp / "train", "train002": tmp / "t002",
                 "cache": tmp / "cache", "work": tmp}
        rng = np.random.RandomState(0)
        toy = make_toy()
        fp = M.encoder_fingerprint(toy.encoder)
        # fake train cache (smoke)
        cd = D.train_cache_dir(paths, True)
        cd.mkdir(parents=True)
        N, F = 6, 40
        np.save(cd / "tokens.npy", rng.randn(N, F, P_TOY, 384).astype(np.float16))
        np.save(cd / "n_obs.npy", np.full(N, F)), np.save(cd / "n_act.npy", np.full(N, F - 1)), np.save(cd / "actions_raw.npy", rng.randn(N, F - 1, 6).astype(np.float32))
        np.savez(cd / "action_stats.npz", mean=np.zeros(6, np.float32), std=np.ones(6, np.float32))
        np.save(cd / "cov0.npy", rng.rand(N, P_TOY).astype(np.float32))
        B.write_json([{"name": "e%d" % i} for i in range(N)], cd / "episodes.json")
        B.write_json({"encoder_fingerprint": fp}, cd / "meta.json")
        (cd / "DONE").write_text("ok")
        # fake eval cache (smoke) + rows
        rows = [{"id": i, "level": l, "rank_in_level": j, "role": "x"} for i, (l, j) in enumerate((l, j) for l in levels for j in range(3))]
        ed = D.eval_cache_dir(paths, True)
        ed.mkdir(parents=True)
        Eo = len(rows)
        np.save(ed / "tokens.npy", rng.randn(Eo, 13, P_TOY, 384).astype(np.float32)), np.save(ed / "actions_raw.npy", rng.randn(Eo, 60, 6).astype(np.float32))
        np.save(ed / "cov0.npy", rng.rand(Eo, P_TOY).astype(np.float32))
        B.write_json(rows, ed / "rows.json"), B.write_json({"encoder_fingerprint": fp}, ed / "meta.json")
        (ed / "DONE").write_text("ok")
        (paths["exp"] / "manifests").mkdir(parents=True)
        B.write_json(rows, paths["exp"] / "manifests" / "eval_rows_smoke.json")
        B.write_json({"episodes": []}, paths["exp"] / "manifests" / "train_smoke.json")
        orig = (S._load_base, D2.count_train_slices, S18.action_stats_from_manifest)
        orig_cuda = torch.cuda.is_available
        torch.cuda.is_available = lambda: False          # toy base model lives on the CPU; on a GPU machine the stages would otherwise pick cuda
        S._load_base = lambda cfg_, paths_, seed, dev: (copy.deepcopy(toy), None, 7, tmp / "base")
        D2.count_train_slices = lambda *a, **k: (len(D.TrainCache(cd)), 0)
        S18.action_stats_from_manifest = lambda *a, **k: (torch.zeros(6), torch.ones(6), 3)
        try:
            c2 = copy.deepcopy(cfg)
            c2["data"]["smoke"]["steps"] = 6
            c2["query"]["grid"] = GRID_TOY
            for arm in cfg["arms"]:
                a = argparse.Namespace(arm=arm, seed=0, smoke=True, dry_run=False, force=False, kind="train")
                assert S.run_train(c2, cfg2, paths, a) == 0
                rd = B.run_dir(paths, B.run_name(arm, 0, True))
                assert (rd / "DONE").exists() and (rd / "finetuned.pt").exists() and (rd / "ckpt_latest.pt").exists()
                assert B.read_json(rd / "train_budget.json")["status"] == "finished" and B.read_json(rd / "train_budget.json")["steps"] == 6
                assert S.run_train(c2, cfg2, paths, a) == 0                                  # DONE -> skip
                assert S.run_evaluate(c2, cfg2, paths, a) == 0
                r = B.read_json(paths["results_dir"] / "eval_smoke" / (B.run_name(arm, 0, True) + ".json"))
                assert r["finetuned_step"] == 6 and list(r["modes"]) == cfg["eval"]["modes_" + arm] and np.isfinite(r["modes"]["main"]["E12_9"])
            a = argparse.Namespace(smoke=True)
            assert S.run_aggregate(c2, cfg2, paths, a) == 0
            out = B.read_json(paths["exp"] / "results_smoke.json")
            assert out["verdict"]["status"] == "not_evaluable" and out["interpretation"] is None and len(out["missing_runs"]) == 6
        finally:
            S._load_base, D2.count_train_slices, S18.action_stats_from_manifest = orig
            torch.cuda.is_available = orig_cuda
    check("stage glue (toy base model, fake caches): train -> evaluate -> aggregate for 3 arms, DONE skip, checkpoint files, results_smoke.json not_evaluable with 1 seed", t_stage_integration)

    log("selftest: passed=%d failed=%d skipped=%d" % (len(PASS), len(FAIL), len(SKIP)))
    for n, e in FAIL:
        log("  FAILED %s: %s" % (n, e))
    return 0 if not FAIL else 1
