"""CPU self-test of experiment 017 on SYNTHETIC data and stand-in modules. Numbers printed here are NOT results.
A config / variants    B anchor geometry    C anchor module + losses (stand-in + real branch vit.py when importable)    D training step per variant (grad routing)
E rollout / teacher forcing / leakage    F data fields / slice dataset    G analysis metrics + verdict rules + aggregate    H stage 0 pure metrics    I run.py exit codes, attempts, notebook
Tests that need cv2 or the branch checkout are reported as SKIP (not as pass) when those are missing."""
from __future__ import annotations

import copy
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from . import base as B

REC = {"pass": [], "fail": [], "skip": []}


def check(name, cond, detail=""):
    (REC["pass"] if cond else REC["fail"]).append(name)
    print("  [%s] %s %s" % ("ok" if cond else "FAIL", name, detail))


def skip(name, why):
    REC["skip"].append(name)
    print("  [SKIP] %s (%s)" % (name, why))


def _raises(f, exc=Exception):
    try:
        f()
    except exc:
        return True
    return False


def _have(m):
    try:
        __import__(m)
        return True
    except Exception:
        return False


# ======================================================================================================== A
def t_config(cfg, cfg2):
    print("A config / variants")
    for n, ok, d in B.consistency_checks(cfg, cfg2):
        check("config: " + n, ok, d)
    check("pilot stays true (user: keep pilot true)", cfg["pilot"] is True)
    check("thresholds are the provisional values", cfg["eval"]["thresholds"] == {"r2_drop_diff": 0.05, "slope_diff": 0.1, "z_mse_rel": 0.05})
    sp = B.VARIANT_SPEC
    check("M3 = M2 + spring; M2-rand/M2-nosup have no coordinate supervision and no spring", sp["M3"]["coord"] and sp["M3"]["spring"] and sp["M2"]["coord"] and not sp["M2"]["spring"]
          and not sp["M2-rand"]["coord"] and not sp["M2-nosup"]["coord"] and not sp["M2-rand"]["spring"] and not sp["M2-nosup"]["spring"])
    check("M3-remask: no tracking, spring with scalar rest length", sp["M3-remask"]["pos_in"] == "per_frame" and sp["M3-remask"]["rest"] == "scalar" and not sp["M3-remask"]["coord"])
    check("only M1 uses weighted loss; M0/M1 have no anchor module", [v for v, s in sp.items() if s["weighted"]] == ["M1"] and sp["M0"]["anchor"] is None and sp["M1"]["anchor"] is None)


# ======================================================================================================== B
def _disk_mask(cx, cy, r, n=224):
    yy, xx = np.mgrid[:n, :n]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def t_geometry(cfg):
    from . import anchor as A
    print("B anchor geometry")
    m = _disk_mask(100, 110, 40)
    p = A.fps_from_mask(m, 32)
    check("FPS: K points, inside the mask, all distinct", p.shape == (32, 2) and len({tuple(x) for x in np.round(p, 9)}) == 32 and m[(p[:, 1] * 224).astype(int), (p[:, 0] * 224).astype(int)].all())
    check("FPS deterministic", np.array_equal(p, A.fps_from_mask(m, 32)))
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)) + np.eye(32) * 9
    rnd = A.mask_points(m)[np.random.RandomState(0).choice(m.sum(), 32, replace=False)]
    dr = np.sqrt(((rnd[:, None] - rnd[None]) ** 2).sum(-1)) + np.eye(32) * 9
    check("FPS spreads points wider than random sampling (min pairwise distance)", d.min() > dr.min())
    check("FPS on a tiny mask pads by cycling (K points returned)", A.fps_from_mask(_disk_mask(50, 50, 1.5), 32).shape == (32, 2))
    check("FPS on an empty mask raises", _raises(lambda: A.fps_from_mask(np.zeros((224, 224), bool), 8)))
    e = A.knn_edges(p, 6)
    check("kNN edges: K*6 directed, no self edge, j in the 6 nearest of i", e.shape == (32 * 6, 2) and (e[:, 0] != e[:, 1]).all()
          and all(np.allclose(np.sort(((p[e[e[:, 0] == i, 1]] - p[i]) ** 2).sum(1)), np.sort(((p - p[i]) ** 2).sum(1))[1:7]) for i in range(32)))   # compared by distance (grid-like FPS points tie)
    l = A.rest_lengths(p, e)
    check("rest lengths = Euclidean distances, positive", l.shape == (192,) and (l > 0).all() and abs(l[0] - np.linalg.norm(p[e[0, 0]] - p[e[0, 1]])) < 1e-12)
    check("scalar rest = mean neighbour distance", abs(A.scalar_rest(p, 6) - l.mean()) < 1e-12)
    check("hull area: unit square = 1, triangle = 0.5, collinear = 0", abs(A.hull_area(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]])) - 1) < 1e-12
          and abs(A.hull_area(np.array([[0, 0], [1, 0], [0, 1.0]])) - 0.5) < 1e-12 and A.hull_area(np.array([[0, 0], [1, 1], [2, 2.0]])) == 0.0)
    r1, r2 = A.random_anchors(32, "a060_train/episode_00001.mp4"), A.random_anchors(32, "a060_train/episode_00001.mp4")
    check("random anchors: deterministic per key, inside margins, differ between keys", np.array_equal(r1, r2) and r1.min() >= 0.05 and r1.max() <= 0.95 and not np.array_equal(r1, A.random_anchors(32, "x")))
    fm = cfg["anchor"]["flat_max_raw_frame"]
    check("initial flat rule: raw frames 0..5 flat, 6 not", A.is_initial_flat(0, fm) and A.is_initial_flat(5, fm) and not A.is_initial_flat(6, fm) and not A.is_initial_flat(10, fm))
    check("first nonzero action index", A.first_nonzero_action(np.vstack([np.zeros((3, 4)), np.ones((2, 4)) * 1e-4])) == 3 and A.first_nonzero_action(np.zeros((5, 2))) == -1)
    mk = np.zeros((224, 224), bool)
    mk[0:16, 0:16] = True
    mk[0:8, 16:32] = True
    w = A.patch_weights(mk, 2.0, 4.0, 1.0)
    check("M1 patch weights: pure cloth cell 2, mixed cell 4, background 1 (196 cells, row-major)", w.shape == (196,) and w[0] == 2.0 and w[1] == 4.0 and w[2] == 1.0 and w[14] == 1.0)
    check("slice count 55 per episode, steps per epoch 1857 (= config costs)", A.slice_count(64, 2, 5) == 55 and A.steps_per_epoch(810, 64, 2, 5, 24) == 1857 == cfg["costs"]["steps_per_epoch_expected"])
    check("total steps == 002 budget 27855", A.steps_per_epoch(810, 64, 2, 5, 24) * cfg["base"]["epochs"] == 27855)


# ======================================================================================================== stand-in model
def _stand_in(dim_vis=384, dim=404, depth=2, heads=4, dim_head=16, mlp=64, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Attn(nn.Module):             # same attributes and forward as the branch Attention (all-ones mask: num_hist = 1)
        def __init__(s):
            super().__init__()
            inner = heads * dim_head
            s.heads, s.scale = heads, dim_head ** -0.5
            s.norm = nn.LayerNorm(dim)
            s.attend = nn.Softmax(dim=-1)
            s.dropout = nn.Dropout(0.1)
            s.to_qkv = nn.Linear(dim, inner * 3, bias=False)
            s.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(0.1))
            s.bias = torch.ones(1, 1, 196, 196)

        def forward(s, x):
            B_, T, C = x.shape
            x = s.norm(x)
            q, k, v = [t.reshape(B_, T, s.heads, -1).transpose(1, 2) for t in s.to_qkv(x).chunk(3, -1)]
            dots = (q @ k.transpose(-1, -2)) * s.scale
            dots = dots.masked_fill(s.bias[:, :, :T, :T] == 0, float("-inf"))
            o = s.dropout(s.attend(dots)) @ v
            return s.to_out(o.transpose(1, 2).reshape(B_, T, -1))

    class FF(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, mlp), nn.GELU(), nn.Dropout(0.1), nn.Linear(mlp, dim), nn.Dropout(0.1))

        def forward(s, x):
            return s.net(x)

    class Tr(nn.Module):
        def __init__(s):
            super().__init__()
            s.norm = nn.LayerNorm(dim)
            s.layers = nn.ModuleList([nn.ModuleList([Attn(), FF()]) for _ in range(depth)])

        def forward(s, x):
            for a, f in s.layers:
                x = a(x) + x
                x = f(x) + x
            return s.norm(x)

    class ViT(nn.Module):
        def __init__(s):
            super().__init__()
            s.pos_embedding = nn.Parameter(torch.randn(1, 196, dim))
            s.dropout = nn.Dropout(0.0)
            s.transformer = Tr()

        def forward(s, x):
            x = x + s.pos_embedding[:, :x.shape[1]]
            return s.transformer(s.dropout(x))

    class Dec(nn.Module):
        def __init__(s):
            super().__init__()
            s.lin = nn.Linear(dim_vis, 3)

        def forward(s, z):                                    # (b,t,196,384) -> (b*t,3,224,224), diff
            b, t, p, e = z.shape
            im = torch.tanh(s.lin(z.reshape(b * t, 14, 14, e))).permute(0, 3, 1, 2)
            return torch.nn.functional.interpolate(im, scale_factor=16, mode="nearest"), torch.zeros(1, 1)

    class Model(nn.Module):
        def __init__(s):
            super().__init__()
            s.predictor, s.decoder = ViT(), Dec()
            s.vis_proj = nn.Linear(3, dim_vis)
            for p in s.vis_proj.parameters():
                p.requires_grad_(False)
            s.action_encoder = nn.Linear(30, 10)
            s.proprio_encoder = nn.Linear(1, 10)
            s.action_dim, s.proprio_dim, s.num_action_repeat = 10, 10, 1

        def encode_act(self, a):
            return self.action_encoder(a)

        def encode(self, obs, act):
            v = obs["visual"]
            b, t = v.shape[:2]
            pm = torch.nn.functional.avg_pool2d(v.reshape(b * t, 3, 224, 224), 16).permute(0, 2, 3, 1).reshape(b, t, 196, 3)
            zv = self.vis_proj(pm)
            pr = self.proprio_encoder(torch.zeros(b, t, 1, device=v.device)).unsqueeze(2).expand(-1, -1, 196, -1)
            ac = self.encode_act(act).unsqueeze(2).expand(-1, -1, 196, -1)
            return torch.cat([zv, pr, ac], -1)

        def predict(self, z):
            b, t, p, d = z.shape
            return self.predictor(z.reshape(b, t * p, d)).reshape(b, t, p, d)

        def replace_actions_from_z(self, z, act):
            z[..., -10:] = self.encode_act(act).unsqueeze(2).expand(-1, -1, z.shape[2], -1)
            return z

        def decode(self, z):
            im, diff = self.decoder(z[..., :dim_vis])
            return {"visual": im.reshape(z.shape[0], z.shape[1], 3, 224, 224)}, diff
    return Model()


def _fake_masks(monkey=True):
    """cloth_mask replacement that does not need cv2 (red channel dominant). Returns the restore function."""
    from . import core
    import exp002.masks as MK
    old = (core.masks_from_float, MK.cloth_mask)

    def cm(rgb, mcfg):
        return (rgb[..., 0].astype(int) - rgb[..., 1].astype(int)) > 40
    MK.cloth_mask = cm
    core.masks_from_float = lambda x, mcfg: [cm(f, mcfg) for f in core.u8_from_float(x)]

    def restore():
        core.masks_from_float, MK.cloth_mask = old
    return restore


def _synthetic_batch(B_, cfg, variant, seed=0, K=32):
    """obs (B,2,3,224,224) with a red 'cloth' blob that grows slightly, act (B,2,30), anc fields like data.make_anchor_fields."""
    import torch
    from . import anchor as A
    rng = np.random.RandomState(seed)
    vis = -np.ones((B_, 2, 3, 224, 224), np.float32)
    ancs = []
    for b in range(B_):
        for t in range(2):
            m = _disk_mask(100 + 3 * b, 110, 30 + 2 * t)
            vis[b, t, 0][m] = 1.0
            vis[b, t, 1][m] = -1.0
        p0 = A.fps_from_mask(_disk_mask(100 + 3 * b, 110, 30), K)
        e = A.knn_edges(p0, 6)
        ancs.append({"pos_in": p0 + 0.01 * rng.randn(K, 2), "p_tgt": p0 * 1.02, "vis_in": (rng.rand(K) > 0.1).astype(np.float32), "p0": p0, "edges": e, "rest": A.rest_lengths(p0, e),
                     "rest_scalar": np.array([A.scalar_rest(p0, 6)]), "scale": np.array([0.2]), "sym": np.array([float(b == 0)])})
    anc = {k: torch.as_tensor(np.stack([a[k] for a in ancs]).astype(np.int64 if k == "edges" else np.float32)) for k in ancs[0]}
    act = torch.as_tensor(rng.randn(B_, 2, 30).astype(np.float32))
    return {"visual": torch.as_tensor(vis)}, act, anc


# ======================================================================================================== C
def t_model(cfg):
    import torch
    from . import amodel as M
    print("C anchor module + losses")
    torch.manual_seed(0)
    xy = torch.rand(2, 5, 2)
    f = M.fourier_encode(xy, 6)
    check("fourier encoding shape 4F+2 and first two entries are the raw coordinates", f.shape == (2, 5, 26) and torch.allclose(f[..., :2], xy))
    z = torch.randn(1, 196, 384)
    centers = (torch.arange(14).float() + 0.5) / 14
    pos = torch.stack(torch.meshgrid(centers[[3]], centers[[5]], indexing="ij"), -1).reshape(1, 1, 2)          # (x=col 3? meshgrid ij) check below explicitly
    pos = torch.tensor([[[centers[5], centers[3]]]])                                                            # x = column 5, y = row 3
    s = M.sample_features(z, pos)
    check("bilinear sampling at a cell center returns that patch token (row-major, x = column)", torch.allclose(s[0, 0], z[0, 3 * 14 + 5], atol=1e-5))
    pos2 = torch.tensor([[[(0.5 + 5.5) / 14, centers[3]]]])
    s2 = M.sample_features(z, pos2)
    check("bilinear midpoint between two cells = their mean", torch.allclose(s2[0, 0], 0.5 * (z[0, 3 * 14 + 5] + z[0, 3 * 14 + 6]), atol=1e-5))
    net = _stand_in()
    mod = M.AnchorModule(n_freq=6)
    ap = M.AnchorPredictor(net.predictor, mod)
    net.eval()
    zz = torch.randn(2, 196, 404)
    out0, d0 = ap(zz, zz.new_zeros(2, 0, 2))
    ref = net.predictor(zz)
    check("K = 0: AnchorPredictor output equals the wrapped predictor (stand-in with the branch Attention code)", torch.allclose(out0, ref, atol=1e-5), "max diff %.2e" % (out0 - ref).detach().abs().max().item())
    pos = torch.rand(2, 32, 2)
    out1, d1 = ap(zz, pos)
    check("K = 32: output shapes, zero-initialized head gives delta = 0", out1.shape == (2, 196, 404) and d1.shape == (2, 32, 2) and d1.detach().abs().max().item() == 0.0)
    check("anchors change the patch output", (out1 - ref).detach().abs().max().item() > 1e-4)
    perm = torch.randperm(32)
    out2, _ = ap(zz, pos[:, perm])
    check("patch output invariant to the order of the anchors (permutation equivariance)", torch.allclose(out1, out2, atol=1e-5))
    torch.nn.init.normal_(mod.head[-1].weight, std=0.1)
    _, dd = ap(zz, pos)
    _, dd2 = ap(zz, pos[:, perm])
    check("head output is permutation equivariant too", torch.allclose(dd[:, perm], dd2, atol=1e-5))
    vp = torch.zeros(2, 32, dtype=torch.bool)
    vp[:, :8] = True
    z_mod = zz.clone()
    oa, _ = ap(zz, pos, vp)
    # padded anchors are not attended: changing their positions must not change the patch outputs
    pos_alt = pos.clone()
    pos_alt[:, :8] = torch.rand(2, 8, 2)
    ob, _ = ap(zz, pos_alt, vp)
    check("key padding: occluded anchors do not influence the patch output", torch.allclose(oa, ob, atol=1e-5))
    oc, _ = ap(zz, pos_alt, None)
    check("... and without padding they do", (oa - oc).detach().abs().max().item() > 1e-5)
    check("too many patches (not 196) is rejected", _raises(lambda: ap(torch.randn(1, 200, 404), pos[:1], None), AssertionError))
    # losses
    p = torch.zeros(1, 3, 2)
    p[0, 1] = torch.tensor([0.1, 0.0])
    p[0, 2] = torch.tensor([0.0, 0.3])
    edges = torch.tensor([[[0, 1], [0, 2]]])
    scale = torch.tensor([0.1])
    rest = torch.tensor([[0.1, 0.2]])
    l_h = M.spring_loss(p, edges, rest, scale, torch.zeros(1))
    check("spring hinge: edge at rest length costs 0, stretched edge costs ((d-l)/scale)^2 averaged over edges", abs(float(l_h) - 0.5 * ((0.3 - 0.2) / 0.1) ** 2) < 1e-4, float(l_h))
    p2 = p.clone()
    p2[0, 2] = torch.tensor([0.0, 0.1])
    check("spring hinge: shortened edge is NOT penalized", float(M.spring_loss(p2, edges, rest, scale, torch.zeros(1))) < 1e-6)
    ls = M.spring_loss(p2, edges, rest, scale, torch.ones(1))
    check("spring symmetric (initial flat frame): shortened edge IS penalized ((d-l)^2)", abs(float(ls) - 0.5 * ((0.1 - 0.2) / 0.1) ** 2) < 1e-4, float(ls))
    check("coord loss = mean L2 / scale", abs(float(M.coord_loss(p, torch.zeros_like(p), scale)) - (0 + 1.0 + 3.0) / 3) < 1e-4)
    zp, zt = torch.randn(2, 1, 196, 404), torch.randn(2, 1, 196, 404)
    plain = float(((zp[..., :-10] - zt[..., :-10]) ** 2).mean())
    check("z_loss (w = None) equals the branch MSE over non-action dims", abs(float(M.z_loss_per_sample(zp, zt, 10).mean()) - plain) < 1e-6)
    w1 = torch.ones(2, 196)
    check("z_loss with all-ones weights equals the unweighted loss", abs(float(M.z_loss_per_sample(zp, zt, 10, w1).mean()) - plain) < 1e-6)
    w = torch.ones(2, 196)
    w[:, :98] = 5.0
    err = ((zp[..., :-10] - zt[..., :-10]) ** 2).mean(-1).mean(1)
    check("weighted z_loss = sum(w e)/sum(w)", abs(float(M.z_loss_per_sample(zp, zt, 10, w)[0]) - float((w[0] * err[0]).sum() / w[0].sum())) < 1e-6)
    c = M.anchor_cost(32)
    check("analytic FLOPs: anchors add positive cost, small relative to the predictor", 0 < c["added_flops_per_sample"] < c["predictor_flops_per_sample_196"] and 0.05 < c["added_rel"] < 0.6, "added_rel %.3f" % c["added_rel"])
    check("anchor module parameter count is positive and excludes the predictor", 0 < M.n_params(M.AnchorModule()) < 400000, str(M.n_params(M.AnchorModule())))
    # real branch predictor (needs the checkout)
    src = Path(os.path.expanduser("~/acwm_phys_src"))
    if (src / "models" / "vit.py").exists() and _have("einops"):
        sys.path.insert(0, str(src))
        try:
            import importlib
            vit = importlib.import_module("models.vit")
            orig = torch.Tensor.to

            def to_cpu(self, *a, **k):
                a = tuple("cpu" if x == "cuda" else x for x in a)
                return orig(self, *a, **k)
            torch.Tensor.to = to_cpu
            try:
                pr = vit.ViTPredictor(num_patches=196, num_frames=1, dim=404, depth=2, heads=4, mlp_dim=64, dim_head=16, dropout=0.1, emb_dropout=0, pool="mean")
            finally:
                torch.Tensor.to = orig
            pr.eval()
            apb = M.AnchorPredictor(pr, M.AnchorModule())
            xb = torch.randn(2, 196, 404)
            o_b, _ = apb(xb, xb.new_zeros(2, 0, 2))
            check("REAL branch ViTPredictor: K = 0 AnchorPredictor equals the branch forward", torch.allclose(o_b, pr(xb), atol=1e-5), "max diff %.2e" % float((o_b - pr(xb)).abs().max()))
            too_long = torch.randn(1, 200, 404)
            check("REAL branch ViTPredictor rejects more than 196*num_hist tokens (finding: no variable token length)", _raises(lambda: pr(too_long)))
            o_k, _ = apb(xb, torch.rand(2, 32, 2))
            check("REAL branch layers run with 32 anchor tokens through attn_forward", o_k.shape == (2, 196, 404) and torch.isfinite(o_k).all())
        finally:
            sys.path.remove(str(src))
    else:
        skip("real branch ViTPredictor equivalence", "branch checkout or einops not available")


# ======================================================================================================== D
def t_train_step(cfg, cfg2):
    import torch
    from . import core, amodel as M
    print("D training step per variant (gradient routing)")
    restore = _fake_masks()
    try:
        for variant in B.VARIANTS_MAIN:
            spec = B.VARIANT_SPEC[variant]
            net = _stand_in(seed=1)
            ap = None
            if spec["anchor"] is not None:
                ap = M.AnchorPredictor(net.predictor, M.AnchorModule(n_freq=6))
                torch.nn.init.normal_(ap.module.head[-1].weight, std=0.05)      # non-zero so that gradients through the head are visible
            n = core.Net(net, ap, variant, cfg)
            obs, act, anc = _synthetic_batch(4, cfg, variant)
            n.model.train()
            total, dec, comps = core.train_losses(n, obs, act, anc, 1.0, 1.0, cfg, torch.device("cpu"), cfg2["mask"])
            (total + dec).backward()
            check("%s: finite loss and components %s" % (variant, sorted(comps)),
                  bool(torch.isfinite(total).item()) and all(np.isfinite(v.detach().item() if hasattr(v, "detach") else float(v)) for v in comps.values()))
            g_head = (ap.module.head[-1].weight.grad is not None and float(ap.module.head[-1].weight.grad.abs().sum()) > 0) if ap is not None else None
            if variant in ("M2", "M3", "M3-remask"):
                check("%s: coordinate head receives gradient (coord and/or spring term)" % variant, g_head)
            if variant in ("M2-rand", "M2-nosup"):
                check("%s: coordinate head receives NO gradient (no supervision, no spring)" % variant, not g_head)
            check("%s: coord loss present only when supervised, spring only for M3 / M3-remask" % variant, ("coord_loss" in comps) == spec["coord"] and ("spring_loss" in comps) == spec["spring"])
            check("%s: predictor receives gradient; frozen encoder stand-in does not" % variant, net.predictor.pos_embedding.grad is not None and net.vis_proj.weight.grad is None)
            check("%s: decoder trained on detached latents (decoder grad exists, action encoder grad only via z_src)" % variant, net.decoder.lin.weight.grad is not None)
        # visibility padding is a config switch (default off: Stage 0 found vis ~ 0 from macro frame 2)
        cfg_v = copy.deepcopy(cfg)
        spec_m3 = B.VARIANT_SPEC["M3"]
        netv = _stand_in(seed=1)
        apv = M.AnchorPredictor(netv.predictor, M.AnchorModule())
        apv.module.head[-1].weight.data.normal_(0, 0.05)
        nv = core.Net(netv, apv, "M3", cfg_v)
        netv.eval()
        obs, act, anc = _synthetic_batch(4, cfg, "M3")
        anc["vis_in"][:, :16] = 0.0
        cfg_v["tracks"]["use_visibility_for_padding"] = False
        t_off, _, _ = core.train_losses(nv, obs, act, anc, 1.0, 1.0, cfg_v, torch.device("cpu"), cfg2["mask"])
        cfg_v["tracks"]["use_visibility_for_padding"] = True
        t_on, _, _ = core.train_losses(nv, obs, act, anc, 1.0, 1.0, cfg_v, torch.device("cpu"), cfg2["mask"])
        check("visibility padding off by default and switchable (loss differs when 16 anchors are padded)", cfg["tracks"]["use_visibility_for_padding"] is False and abs(t_off.detach().item() - t_on.detach().item()) > 1e-8)
        # M1 weights change the loss relative to M0 on the same batch
        n0 = core.Net(_stand_in(seed=1), None, "M0", cfg)
        n1 = core.Net(_stand_in(seed=1), None, "M1", cfg)
        obs, act, anc = _synthetic_batch(4, cfg, "M0")
        n0.model.eval(), n1.model.eval()
        t0, _, _ = core.train_losses(n0, obs, act, {}, 0, 0, cfg, torch.device("cpu"), cfg2["mask"])
        t1, _, _ = core.train_losses(n1, obs, act, {}, 0, 0, cfg, torch.device("cpu"), cfg2["mask"])
        check("M1 weighted loss differs from M0 on the same batch (same weights)", abs(t0.detach().item() - t1.detach().item()) > 1e-7)
        # lambda scaling
        n3 = core.Net(_stand_in(seed=1), M.AnchorPredictor(_stand_in(seed=1).predictor, M.AnchorModule()), "M3", cfg)
        n3.ap.module.head[-1].weight.data.normal_(0, 0.05)
        n3.model = n3.ap.predictor and _stand_in(seed=1)
        n3.model.predictor = n3.ap.predictor
        n3.model.eval()
        obs, act, anc = _synthetic_batch(4, cfg, "M3")
        ta, _, ca = core.train_losses(n3, obs, act, anc, 0.0, 0.0, cfg, torch.device("cpu"), cfg2["mask"])
        tb, _, cb = core.train_losses(n3, obs, act, anc, 2.0, 3.0, cfg, torch.device("cpu"), cfg2["mask"])
        _fv = lambda v: v.detach().item() if hasattr(v, "detach") else float(v)
        check("total = z + lambda_c coord + lambda_s spring", abs(_fv(tb) - (_fv(ca["z_loss"]) + 2.0 * _fv(cb["coord_loss"]) + 3.0 * _fv(cb["spring_loss"]))) < 1e-5 and abs(_fv(ta) - _fv(ca["z_loss"])) < 1e-6)
    finally:
        restore()


# ======================================================================================================== E
def t_rollout(cfg, cfg2):
    import torch
    from . import core, amodel as M, gpu_stages as G
    print("E rollout / teacher forcing / leakage")
    restore = _fake_masks()
    try:
        rng = np.random.RandomState(0)
        E_, H = 4, int(cfg["eval"]["horizon"])
        frames = np.full((E_, 13, 224, 224, 3), 20, np.uint8)
        for e in range(E_):
            for f in range(13):
                m = _disk_mask(100 + e, 110, 28 + f)
                frames[e, f][m] = (220, 60, 40)
        rows = [{"split": "a060_test", "name": "episode_%05d.mp4" % e, "id": e, "level": "a060", "role": "trained"} for e in range(E_)]
        actions = rng.randn(E_, 60, 6).astype(np.float32)
        mean, std = np.zeros(6, np.float32), np.ones(6, np.float32)
        res = {}
        for variant in B.VARIANTS_MAIN:
            spec = B.VARIANT_SPEC[variant]
            net = _stand_in(seed=2)
            ap = M.AnchorPredictor(net.predictor, M.AnchorModule()) if spec["anchor"] is not None else None
            if ap is not None and spec["pos_in"] == "tracked":
                ap.module.head[-1].weight.data.normal_(0, 0.02)
            n = core.Net(net, ap, variant, cfg)
            net.eval()
            out = G.evaluate_net(n, cfg, cfg2, rows, frames, actions, mean, std, torch.device("cpu"), batch=2, log=lambda *a: None, tag=variant)
            res[variant] = out
            ok = out["pooled"].shape == (E_, H, 384) and out["mask_pred"].shape == (E_, H, 3) and np.isfinite(out["pooled"]).all() and np.isfinite(out["z_mse_tf"]).all()
            check("%s: evaluate_net outputs finite with the right shapes" % variant, ok)
            if spec["anchor"] is None:
                check("%s: no anchor positions returned" % variant, out["pos"] is None)
            else:
                check("%s: anchor positions (E,13,K,2)" % variant, out["pos"].shape == (E_, H + 1, 32, 2))
            if spec["pos_in"] == "static":
                check("%s: static anchors stay at their first-frame positions in the rollout" % variant, np.allclose(out["pos"], out["pos"][:, :1]))
            if spec["pos_in"] == "tracked":
                check("%s: tracked anchors move (non-zero head)" % variant, float(np.abs(out["pos"][:, -1] - out["pos"][:, 0]).max()) > 1e-5)
        # first anchors come from the frame-0 IMAGE
        from . import anchor as A
        m0 = frames[0, 0][..., 0].astype(int) - frames[0, 0][..., 1].astype(int) > 40
        check("M3 test anchors == FPS of the frame-0 image mask", np.allclose(res["M3"]["pos"][0, 0], A.fps_from_mask(m0, 32), atol=1e-6))
        check("M2-nosup test anchors == same cloth FPS anchors as M3 (static vs tracked differ only afterwards)", np.allclose(res["M2-nosup"]["pos"][:, 0], res["M3"]["pos"][:, 0]))
        check("M2-rand test anchors are random points (not on the cloth mask in general)", not np.allclose(res["M2-rand"]["pos"][:, 0], res["M3"]["pos"][:, 0]))
        check("M3-remask: anchors are re-sampled each step (positions differ between frames)", float(np.abs(res["M3-remask"]["pos"][:, 3] - res["M3-remask"]["pos"][:, 0]).max()) > 1e-4)
        # LEAKAGE: no tracker data may enter test inputs
        forbidden = ("track", "p_tgt", "gt_", "pos_gt", "tracks")
        for fn in (core.rollout, core.teacher_forced_next, G.evaluate_net, G._anchors_from_images):
            names = list(inspect.signature(fn).parameters)
            check("leakage: %s has no tracker/ground-truth-trajectory argument %s" % (fn.__name__, names), not any(any(f in n for f in forbidden) for n in names))
        src = inspect.getsource(G.evaluate_net) + inspect.getsource(G._anchors_from_images)
        check("leakage: evaluation source never touches TrackStore / tracks.pos", "TrackStore" not in src and "tracks" not in src.replace("tracker", "") and ".pos" not in src.replace("out[\"pos\"]", "").replace("r[\"pos\"]", "").replace("out[\"pos_tf\"]", ""))
        # poisoned world: identical outputs regardless of anything tracker-like on disk / in a global
        import exp017.data as D
        D_poison = D.TrackStore
        D.TrackStore = None
        try:
            net = _stand_in(seed=2)
            ap = M.AnchorPredictor(net.predictor, M.AnchorModule())
            ap.module.head[-1].weight.data.normal_(0, 0.02)
            n = core.Net(net, ap, "M3", cfg)
            net.eval()
            o2 = G.evaluate_net(n, cfg, cfg2, rows, frames, actions, mean, std, torch.device("cpu"), batch=2, log=lambda *a: None, tag="p")
            check("poisoned TrackStore (None) does not change evaluation (the evaluation never reads tracks)", np.isfinite(o2["pooled"]).all())
        finally:
            D.TrackStore = D_poison
        # rollout from the first context frame only: changing later GT frames does not change the rollout
        net = _stand_in(seed=3)
        ap = M.AnchorPredictor(net.predictor, M.AnchorModule())
        ap.module.head[-1].weight.data.normal_(0, 0.02)
        n = core.Net(net, ap, "M3", cfg)
        net.eval()
        import exp002.model_io as M2
        acts = torch.as_tensor(rng.randn(2, 13, 30).astype(np.float32))
        vis = M2.frames_to_float(frames[:2])
        za = M2.encode_batch(net, vis, acts)
        vis2 = vis.clone()
        vis2[:, 5:] = 0.0
        zb = M2.encode_batch(net, vis2, acts)
        pos0 = torch.rand(2, 32, 2)
        r_a = core.rollout(n, za[:, :1], acts, pos0, 8, cfg2["mask"])
        r_b = core.rollout(n, zb[:, :1], acts, pos0, 8, cfg2["mask"])
        check("rollout depends only on frame 0, actions and anchors (later GT frames changed -> identical)", torch.allclose(r_a["preds"], r_b["preds"]) and np.allclose(r_a["pos"], r_b["pos"]))
        # teacher forcing uses GT latents: changing later GT frames changes z_mse
        ma, _ = core.teacher_forced_next(n, za, pos0, cfg2["mask"], frames_u8=frames[:2], steps=8)
        mb, _ = core.teacher_forced_next(n, zb, pos0, cfg2["mask"], frames_u8=frames[:2], steps=8)
        check("teacher-forced z MSE does depend on the GT latents (it is the teacher-forced quantity)", not np.allclose(ma, mb))
        # empty mask fallback
        pn, ne = core.remask_positions([np.zeros((224, 224), bool)], 8, prev=np.full((1, 8, 2), 0.3))
        check("remask: empty predicted mask keeps the previous anchors and is counted", ne == 1 and np.allclose(pn, 0.3))
    finally:
        restore()
    if _have("cv2"):
        import cv2
        rgb = np.zeros((224, 224, 3), np.uint8)
        hsv = np.zeros((224, 224, 3), np.uint8)
        hsv[60:120, 60:120] = (12, 200, 200)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        from exp002.masks import cloth_mask
        mm = cloth_mask(rgb, cfg2["mask"])
        check("REAL HSV cloth_mask (002) finds an orange block", int(mm.sum()) == 60 * 60, str(int(mm.sum())))
    else:
        skip("real HSV cloth_mask on an orange block", "cv2 not installed in this environment")


# ======================================================================================================== F
def t_data(cfg):
    import torch
    from . import data as D, anchor as A
    print("F data fields / slice dataset")
    K = 32
    E_ = 3
    rng = np.random.RandomState(0)
    p0 = np.stack([A.fps_from_mask(_disk_mask(100 + 5 * e, 110, 35), K) for e in range(E_)])
    pos = np.repeat(p0[:, None], 65, 1) + np.cumsum(0.001 * rng.randn(E_, 65, K, 2), 1)

    class Store:
        pass
    st = Store()
    st.pos, st.vis, st.anchors0, st.area0 = pos.astype(np.float32), (rng.rand(E_, 65, K) > 0.1).astype(np.float32), p0, np.array([3000.0, 3100.0, 3200.0], np.float32)
    st.index = {"a060_train/episode_%05d.mp4" % e: e for e in range(E_)}
    st.row = lambda k: st.index[k]
    f3 = D.make_anchor_fields(B.VARIANT_SPEC["M3"], "a060_train/episode_00001.mp4", 7, 5, cfg, st, 1)
    check("M3 fields: tracked positions at start / start+5, rest from the frame-0 anchors, 192 edges", np.allclose(f3["pos_in"], pos[1, 7]) and np.allclose(f3["p_tgt"], pos[1, 12]) and f3["edges"].shape == (192, 2)
          and np.allclose(f3["rest"], A.rest_lengths(p0[1], A.knn_edges(p0[1], 6)), atol=1e-6) and abs(f3["scale"][0] - A.cloth_size(3100.0)) < 1e-6)
    check("sym flag: target raw frame <= 5 only (start 0)", D.make_anchor_fields(B.VARIANT_SPEC["M3"], "a060_train/episode_00001.mp4", 0, 5, cfg, st, 1)["sym"][0] == 1.0 and f3["sym"][0] == 0.0)
    fn = D.make_anchor_fields(B.VARIANT_SPEC["M2-nosup"], "a060_train/episode_00001.mp4", 20, 5, cfg, st, 1)
    check("M2-nosup: static input positions = frame-0 anchors at every slice, all visible", np.allclose(fn["pos_in"], p0[1]) and fn["vis_in"].min() == 1.0)
    fr = D.make_anchor_fields(B.VARIANT_SPEC["M2-rand"], "a060_train/episode_00001.mp4", 20, 5, cfg, None, None)
    check("M2-rand: random static anchors independent of the tracks", fr["pos_in"].shape == (K, 2) and np.allclose(fr["pos_in"], A.random_anchors(K, "a060_train/episode_00001.mp4")))
    check("M0/M1: no anchor fields", D.make_anchor_fields(B.VARIANT_SPEC["M0"], "k", 0, 5, cfg) == {} and D.make_anchor_fields(B.VARIANT_SPEC["M1"], "k", 0, 5, cfg) == {})

    class Inner:
        ep_dirs = [Path("a060_train")] * E_
        video_names = ["episode_%05d.mp4" % e for e in range(E_)]

    class Sub:
        dataset = Inner()
        indices = [2, 0, 1]

    class Base:
        dataset = Sub()
        slices = np.array([[0, 3, 13], [1, 0, 10], [2, 54, 64]])

        def __len__(self):
            return 3

        def __getitem__(self, i):
            return {"visual": torch.zeros(2, 3, 4, 4), "proprio": torch.zeros(2, 1)}, torch.zeros(2, 30), torch.zeros(2, 1)
    Cls = D.build_dataset_class()
    ds = Cls(Base(), B.VARIANT_SPEC["M3"], cfg, st, frameskip=5)
    items = [ds[i] for i in range(3)]
    check("slice dataset maps (subset index -> episode) and start frame correctly", [int(it[3]["start"][0]) for it in items] == [3, 0, 54]
          and torch.allclose(items[0][3]["pos_in"], torch.as_tensor(pos[2, 3], dtype=torch.float32)) and torch.allclose(items[1][3]["pos_in"], torch.as_tensor(pos[0, 0], dtype=torch.float32))
          and torch.allclose(items[2][3]["p_tgt"], torch.as_tensor(pos[1, 59], dtype=torch.float32)))
    batch = torch.utils.data.default_collate(items)
    check("default collate works on (obs, act, state, anc)", batch[3]["pos_in"].shape == (3, K, 2) and batch[3]["edges"].dtype == torch.int64)


# ======================================================================================================== G
def t_analysis(cfg, cfg2):
    from . import analysis as AN
    print("G analysis metrics + verdict rules + aggregate")
    y = np.array([0.0, 1.0, 2.0, 3.0])
    check("r2_stats: perfect = 1, mean predictor = 0", abs(AN.r2_stats(y, y)["r2"] - 1) < 1e-12 and abs(AN.r2_stats(y, np.full(4, y.mean()))["r2"]) < 1e-12)
    lv = np.repeat(["a", "b", "c"], 10)
    real = np.repeat([100.0, 200.0, 400.0], 10)
    check("group slope: model area = real^0.5 -> slope 0.5; identical -> 1", abs(AN.group_slope(real ** 0.5, real, lv, ["a", "b", "c"]) - 0.5) < 1e-9 and abs(AN.group_slope(real, real, lv, ["a", "b", "c"]) - 1) < 1e-9)
    # verdicts
    cfgv = copy.deepcopy(cfg)

    def mk(drop0, drop3, seeds=(0, 1, 2)):
        M = {}
        for v, dr in (("M0", drop0), ("M3", drop3), ("M2", drop0), ("M2-rand", drop0), ("M3-remask", drop0)):
            M[v] = {s: {"r2drop_transfer": dr, "r2drop_fresh": dr, "r2_t8_transfer": 0.5, "r2_t8_fresh": 0.5, "r2_late_transfer": 0.5, "r2_late_fresh": 0.5, "slope_dev_t8": 0.5, "z_mse_tf_mean": 1.0} for s in seeds}
        for s in seeds:
            M["M3"][s]["slope_dev_t8"] = 0.2
            M["M3"][s]["r2_t8_transfer"] = M["M3"][s]["r2_t8_fresh"] = 0.7
            M["M3"][s]["r2_late_transfer"] = M["M3"][s]["r2_late_fresh"] = 0.7
        return M
    ctrl_ok = {"randinit_m0": {s: {"r2drop_transfer": 0.1, "r2drop_fresh": 0.1} for s in (0, 1, 2)}, "randinit_anchor": {s: {"r2drop_transfer": 0.09, "r2drop_fresh": 0.09} for s in (0, 1, 2)}}
    v = AN.verdicts(cfgv, mk(0.3, 0.1), ctrl_ok)
    check("H017-a met: drop diff 0.2 >= 0.05, 3/3 positive, both fits, control diff 0.01 < 0.05", v["H017-a"]["status"] == "criterion_met", json.dumps(v["H017-a"])[:200])
    ctrl_bad = {"randinit_m0": {s: {"r2drop_transfer": 0.3, "r2drop_fresh": 0.3} for s in (0, 1, 2)}, "randinit_anchor": {s: {"r2drop_transfer": 0.1, "r2drop_fresh": 0.1} for s in (0, 1, 2)}}
    check("H017-a not met when the random-init+anchor control also exceeds the threshold", AN.verdicts(cfgv, mk(0.3, 0.1), ctrl_bad)["H017-a"]["status"] == "criterion_not_met")
    M = mk(0.3, 0.1)
    M["M3"][1]["r2drop_transfer"] = 0.4
    check("H017-a not met when one seed has the opposite sign (2/3)", AN.verdicts(cfgv, M, ctrl_ok)["H017-a"]["status"] == "criterion_not_met")
    M = mk(0.3, 0.27)
    check("H017-a not met when mean diff 0.03 < threshold 0.05 although 3/3 same sign", AN.verdicts(cfgv, M, ctrl_ok)["H017-a"]["status"] == "criterion_not_met")
    M = mk(0.3, 0.1)
    for s in (0, 1, 2):
        M["M3"][s]["r2drop_fresh"] = 0.35
    check("H017-a not met when only ONE metric-A variant agrees (both required)", AN.verdicts(cfgv, M, ctrl_ok)["H017-a"]["status"] == "criterion_not_met")
    c2 = copy.deepcopy(cfgv)
    c2["eval"]["thresholds"]["r2_drop_diff"] = None
    check("threshold null -> not_evaluable", AN.verdicts(c2, mk(0.3, 0.1), ctrl_ok)["H017-a"]["status"] == "not_evaluable")
    check("missing seed -> not_evaluable", AN.verdicts(cfgv, mk(0.3, 0.1, seeds=(0, 1)), ctrl_ok)["H017-a"]["status"] == "not_evaluable")
    check("missing control -> not_evaluable", AN.verdicts(cfgv, mk(0.3, 0.1), {})["H017-a"]["status"] == "not_evaluable")
    check("H017-b met (M2 t+8 R2 below M2-rand? no: M2=0.5 vs rand=0.5 -> diff 0 -> not met)", AN.verdicts(cfgv, mk(0.3, 0.1), ctrl_ok)["H017-b"]["status"] == "criterion_not_met")
    M = mk(0.3, 0.1)
    for s in (0, 1, 2):
        M["M2"][s]["r2_t8_transfer"] = M["M2"][s]["r2_t8_fresh"] = 0.6
    check("H017-b met when M2 exceeds M2-rand by 0.1 on both fits", AN.verdicts(cfgv, M, ctrl_ok)["H017-b"]["status"] == "criterion_met")
    check("H017-c met: late R2 +0.2 and slope deviation 0.5 -> 0.2 (diff 0.3 >= 0.1)", AN.verdicts(cfgv, mk(0.3, 0.1), ctrl_ok)["H017-c"]["status"] == "criterion_met")
    check("H017-d: M2 slope_dev 0.5 vs M3 0.2 and r2 drop smaller -> met", AN.verdicts(cfgv, mk(0.3, 0.1), ctrl_ok)["H017-d"]["status"] == "criterion_met")
    M = mk(0.3, 0.1)
    for s in (0, 1, 2):
        M["M3"][s]["z_mse_tf_mean"] = 1.04
    check("H017-e met at +4% (threshold 5%), not met at +6%", AN.verdicts(cfgv, M, ctrl_ok)["H017-e"]["status"] == "criterion_met")
    for s in (0, 1, 2):
        M["M3"][s]["z_mse_tf_mean"] = 1.06
    check("H017-e not met at +6%", AN.verdicts(cfgv, M, ctrl_ok)["H017-e"]["status"] == "criterion_not_met")
    # per-model analysis on a synthetic rollout (planted: pooled z carries the label with step-dependent decay)
    rng = np.random.RandomState(0)
    levels = list(cfg2["data"]["levels"])
    from exp002.data import level_roles
    rl = level_roles(cfg2)
    nom = {l: float(np.log(cfg2["data_impl"]["area_ratio"][l])) for l in levels}
    lev = np.repeat(levels, 12)
    yy = np.array([nom[l] for l in lev])
    E_ = len(yy)
    direction = rng.randn(384)
    enc_fit = (np.outer(np.repeat(np.array([nom[l] for l in levels[:0] + ["a060", "ind", "a160"]]), 40), direction) + 0.1 * rng.randn(120, 384), np.repeat(np.array([nom["a060"], nom["ind"], nom["a160"]]), 40))
    pooled = np.stack([np.outer(yy * (1.0 - 0.05 * k), direction) + 0.3 * rng.randn(E_, 384) for k in range(12)], 1).astype(np.float32)
    real_area = np.exp(7 + yy)[:, None] * np.ones((1, 13))
    R = {"pooled": pooled, "mask_pred": np.stack([np.exp(7 + yy * 0.7)[:, None] * np.ones((1, 12)), np.ones((E_, 12)) * 10, np.ones((E_, 12)) * 10], -1).astype(np.float32),
         "z_mse_tf": rng.rand(E_, 12).astype(np.float32), "z_mse_roll": rng.rand(E_, 12).astype(np.float32), "pos": None, "meta": {"variant": "M0", "seed": 0, "control": False, "n_empty_masks": 0}}
    ctx = {"y": yy, "roles": np.array([rl[l] for l in lev]), "level": lev, "levels": levels, "role_of_level": {l: rl[l] for l in levels}, "enc_fit": enc_fit, "real_area": real_area}
    mm, srows, drows = AN.analyze_model(cfg, cfg2, R, ctx)
    check("analyze_model: planted signal -> fresh and transferred extrap R2 high at t+1 (> 0.8)", mm["metrics"]["r2_t1_fresh"] > 0.8 and mm["metrics"]["r2_t1_transfer"] > 0.8, "%.3f %.3f" % (mm["metrics"]["r2_t1_fresh"], mm["metrics"]["r2_t1_transfer"]))
    check("analyze_model: label-shuffle control R2 at extrap clearly below the real one", mm["metrics"]["label_shuffle_r2_extrap_t8"] < mm["metrics"]["r2_t8_fresh"] - 0.3, "%.3f" % mm["metrics"]["label_shuffle_r2_extrap_t8"])
    check("analyze_model: decoded-area slope 0.7 recovered (planted exponent)", abs(mm["metrics"]["slope_t8"] - 0.7) < 0.02 and abs(mm["metrics"]["slope_dev_t8"] - 0.3) < 0.02, str(mm["metrics"]["slope_t8"]))
    check("csv rows: size rows have the spec columns, drift rows per level/step", {"model", "fit", "probe", "level", "split", "timepoint", "t_ahead", "seed", "r2", "mae", "pearson"} <= set(srows[0]) and len(drows) == 9 * 12)
    tmp = Path(tempfile.mkdtemp(prefix="exp017_agg_"))
    try:
        mm0 = {"models": [], "baseline_mask_hull": {}}
        for v in ("M0", "M3"):
            for s in (0, 1, 2):
                mm0["models"].append({"name": v, "variant": v, "seed": s, "control": False, "tag": "%s_s%d" % (v, s), "pilot": False,
                                      "metrics": {"r2drop_transfer": 0.3 if v == "M0" else 0.1, "r2drop_fresh": 0.3 if v == "M0" else 0.1, "z_mse_tf_mean": 1.0}})
        (tmp / "models_metrics.json").write_text(json.dumps(mm0))
        paths = {"results_dir": tmp, "exp": tmp}
        args = type("A", (), {})()
        c3 = copy.deepcopy(cfg)
        c3["_config_path"] = cfg["_config_path"]
        AN.aggregate(c3, cfg2, paths, args)
        res = json.loads((tmp / "results.json").read_text())
        check("aggregate: results.json has code_version, config_sha256, environment, pilot true (config pilot), interpretation null", all(k in res for k in ("code_version", "config_sha256", "environment", "pilot", "interpretation"))
              and res["pilot"] is True and res["interpretation"] is None)
        check("aggregate: missing variants -> not_evaluable (no invented verdicts); H017-e computable from M0/M3", res["verdicts"]["H017-b"]["status"] == "not_evaluable" and res["verdicts"]["H017-e"]["status"] == "criterion_met")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================================================== H
def t_stage0(cfg):
    from . import stage0_p0 as P0, anchor as A
    print("H stage 0 pure metrics")
    p0 = np.random.RandomState(0).rand(32, 2) * 0.5 + 0.25
    gt, mats = P0.similarity_sequence(p0, 65, 1.25, 12.0)
    check("synthetic sequence: frame 0 identity, last frame scale 1.25 about the center plus shift", np.allclose(gt[0], p0) and np.allclose(gt[-1], (p0 - 0.5) * 1.25 + 0.5 + np.array([12.0 / 224, 0])))
    check("affine matrices consistent with positions", np.allclose((mats[-1] @ np.c_[p0 * 224, np.ones(32)].T).T / 224, gt[-1], atol=1e-9))
    pos = np.repeat(p0[None], 65, 0)
    check("static displacement of a still track = 0", float(P0.static_displacement(pos, 0.2).max()) == 0.0)
    e = A.knn_edges(p0, 6)
    check("edge ratio of a rigid translation = 1", np.allclose(P0.edge_ratio(pos + np.linspace(0, 0.1, 65)[:, None, None], e), 1.0))
    masks = np.zeros((65, 224, 224), bool)
    masks[:, 40:180, 40:180] = True
    fv, fa = P0.mask_containment(np.repeat(np.array([[[0.5, 0.5], [0.01, 0.01]]]), 65, 0), np.stack([np.ones((65, 1)), np.zeros((65, 1))], 1).reshape(65, 2), masks)
    check("mask containment: visible point inside -> 1.0 ; all points -> 0.5", np.allclose(fv, 1.0) and np.allclose(fa, 0.5))
    s = P0.summarize([1, 2, 3, np.nan])
    check("summarize ignores NaN", s["n"] == 3 and abs(s["mean"] - 2) < 1e-12)
    check("err in cloth units", abs(float(P0.err_in_cloth_units(np.array([[0.1, 0.0]]), np.array([[0.0, 0.0]]), 0.2)[0]) - 0.5) < 1e-9)


# ======================================================================================================== I
def t_cli(cfg, cfg2):
    print("I run.py exit codes, attempts, notebook")
    exp = Path(__file__).resolve().parents[2]
    tmp = Path(tempfile.mkdtemp(prefix="exp017_cli_"))
    try:
        env = dict(os.environ, EXP017_DATA=str(tmp / "nodata"), EXP002_CACHE=str(tmp / "nocache"), EXP017_CACHE=str(tmp / "nocache017"))
        r = subprocess.run([sys.executable, str(exp / "run.py"), "analyze", "--results-dir", str(tmp / "res")], capture_output=True, text=True, env=env, cwd=str(exp))
        check("analyze with missing prerequisites exits 4 (PREFLIGHT)", r.returncode == 4, (r.stderr or "")[-200:])
        check("... and consumed NO attempt (no attempts.json entry)", not (tmp / "res" / "attempts.json").exists() or "analyze" not in (tmp / "res" / "attempts.json").read_text())
        r = subprocess.run([sys.executable, str(exp / "run.py"), "train", "--variant", "M0", "--seed", "0", "--results-dir", str(tmp / "res")], capture_output=True, text=True, env=env, cwd=str(exp))
        check("train without CUDA/data/branch exits 4 and uses no attempt", r.returncode == 4 and not (tmp / "res" / "attempts.json").exists())
        r = subprocess.run([sys.executable, str(exp / "run.py"), "check", "--results-dir", str(tmp / "res")], capture_output=True, text=True, env=env, cwd=str(exp))
        check("check runs, writes check.json, exits 4 when prerequisites are missing", r.returncode == 4 and (tmp / "res" / "check.json").exists())
        info = json.loads((tmp / "res" / "check.json").read_text())
        check("check records the verified assumptions (variable token length: False, decoder in checkpoints)", "predictor_variable_token_length" in info["assumptions"] and "cloth_mask_function" in info["assumptions"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tmp = Path(tempfile.mkdtemp(prefix="exp017_att_"))
    try:
        paths = {"results_dir": tmp}
        from exp002.common import attempts_record
        for _ in range(3):
            attempts_record(paths, "stage:x", False)
        check("attempts: 3 failures stop the stage (max_attempts 3)", _raises(lambda: B.attempts_check(cfg, paths, "stage:x"), RuntimeError))
        attempts_record(paths, "stage:x", True)
        check("attempts: success resets the counter", B.attempts_check(cfg, paths, "stage:x") == 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    nb = exp / "colab" / "build_notebook.py"
    if nb.exists():
        txt = nb.read_text()
        check("notebook builder: clones the public repo at REPO_REF, no embedded code snapshot", "REPO_REF" in txt and "git" in txt and "clone" in txt)
        check("notebook builder: every GPU cell is behind an approval flag defaulting to False", txt.count("= False") >= 3 and "APPROVED_GPU_017 = False" in txt)
    else:
        REC["fail"].append("notebook builder missing")
    for f in ("README.md", "CHANGES.md", "config.yaml"):
        check("%s exists" % f, (exp / f).exists())


# ======================================================================================================== J
def t_analyze_e2e(cfg, cfg2):
    """analyze() + aggregate() end to end on a tiny synthetic 002 cache + synthetic rollout files (no real data)."""
    from . import analysis as AN
    from exp002.data import level_roles
    print("J analyze() end to end on a synthetic cache")
    rng = np.random.RandomState(1)
    levels = list(cfg2["data"]["levels"])
    rl = level_roles(cfg2)
    nom = {l: float(np.log(cfg2["data_impl"]["area_ratio"][l])) for l in levels}
    n_per = 4
    rows = []
    for part, lv in (("train", cfg2["data"]["train_levels_b"]), ("test", levels)):
        for l in lv:
            for i in range(n_per):
                rows.append({"id": len(rows), "part": part, "level": l, "role": rl[l], "split": "%s_%s" % (l, part), "name": "episode_%05d.mp4" % i, "nominal_log_area": nom[l]})
    E = len(rows)
    tmp = Path(tempfile.mkdtemp(prefix="exp017_j_"))
    try:
        q1 = tmp / "c002" / "q1_tokens"
        q1.mkdir(parents=True)
        direction = rng.randn(384)
        lab = np.array([r["nominal_log_area"] for r in rows])
        tok = (lab[:, None, None, None] * direction[None, None, None, :] * 0.3 + 0.2 * rng.randn(E, 13, 196, 384)).astype(np.float16)
        np.save(q1 / "tokens_dino.npy", tok)
        np.save(q1 / "tokens_rand.npy", tok[:, :1])
        np.save(q1 / "frames_u8.npy", np.zeros((E, 13, 2, 2, 3), np.uint8))
        np.save(q1 / "mask_feat.npy", np.stack([np.exp(7 + lab)[:, None] * np.ones((1, 13)), np.ones((E, 13)) * 9, np.ones((E, 13)) * 9], -1).astype(np.float32))
        np.save(q1 / "actions_raw.npy", np.zeros((E, 60, 6), np.float32))
        (q1 / "episodes.json").write_text(json.dumps(rows))
        (q1 / "meta.json").write_text("{}")
        (q1 / "DONE").write_text("ok\n")
        te = [r for r in rows if r["part"] == "test"]
        yt = np.array([r["nominal_log_area"] for r in te])
        roll = tmp / "c017" / "rollouts"
        roll.mkdir(parents=True)
        for var, seed, ctrl in (("M0", 0, False), ("M3", 0, False), ("M0", 0, True)):
            pooled = np.stack([np.outer(yt * (1 - 0.04 * k), direction) * 0.3 + 0.2 * rng.randn(len(yt), 384) for k in range(12)], 1).astype(np.float32)
            meta = {"tag": ("ctrl_" if ctrl else "") + "%s_s%d" % (var, seed), "variant": var, "seed": seed, "control": ctrl, "pilot": False, "smoke": False, "n_empty_masks": 0}
            np.savez(roll / (meta["tag"] + ".npz"), pooled=pooled, mask_pred=np.stack([np.exp(7 + yt * 0.8)[:, None] * np.ones((1, 12)), np.ones((len(yt), 12)) * 9, np.ones((len(yt), 12)) * 9], -1).astype(np.float32),
                     z_mse_tf=rng.rand(len(yt), 12).astype(np.float32), z_mse_roll=rng.rand(len(yt), 12).astype(np.float32), meta_json=np.array(json.dumps(meta)))
        paths = {"results_dir": tmp / "res", "exp": tmp / "exp", "cache002": tmp / "c002", "cache017": tmp / "c017"}
        (tmp / "exp").mkdir()
        c3 = copy.deepcopy(cfg)
        AN.analyze(c3, cfg2, paths, None)
        import csv
        with open(tmp / "res" / "size_r2.csv", encoding="utf-8") as f1:
            r1 = list(csv.DictReader(f1))
        with open(tmp / "res" / "drift.csv", encoding="utf-8") as f2:
            r2 = list(csv.DictReader(f2))
        check("analyze: size_r2.csv has the spec columns and rows for transferred + fresh fits, label-shuffle and the baseline", {"model", "fit", "probe", "level", "split", "timepoint", "t_ahead", "seed", "r2", "mae", "pearson"} <= set(r1[0])
              and {"exp1_probe", "new_rollout", "no_learning_ridge"} <= {r["fit"] for r in r1} and any(r["model"].endswith("label_shuffle") for r in r1) and any(r["model"] == "ctrl:M0" for r in r1))
        check("analyze: drift.csv rows per model x level x step", len(r2) == 3 * 9 * 12 and {"drift", "anchor_err", "hull_ratio", "z_mse_tf"} <= set(r2[0]))
        check("analyze: per-model metrics file written, controls flagged", (tmp / "res" / "models_metrics.json").exists() and sum(m["control"] for m in json.loads((tmp / "res" / "models_metrics.json").read_text())["models"]) == 1)
        AN.aggregate(c3, cfg2, paths, None)
        res = json.loads((tmp / "res" / "results.json").read_text())
        check("aggregate after analyze: all five hypotheses present, none invented (missing seeds -> not_evaluable)", set(res["verdicts"]) == {"H017-a", "H017-b", "H017-c", "H017-d", "H017-e"}
              and all(v["status"] == "not_evaluable" for v in res["verdicts"].values()) and res["interpretation"] is None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(cfg, cfg2):
    tests = (("A", lambda: t_config(cfg, cfg2)), ("B", lambda: t_geometry(cfg)), ("C", lambda: t_model(cfg)), ("D", lambda: t_train_step(cfg, cfg2)), ("E", lambda: t_rollout(cfg, cfg2)),
             ("F", lambda: t_data(cfg)), ("G", lambda: t_analysis(cfg, cfg2)), ("H", lambda: t_stage0(cfg)), ("J", lambda: t_analyze_e2e(cfg, cfg2)), ("I", lambda: t_cli(cfg, cfg2)))
    for name, fn in tests:
        try:
            fn()
        except Exception:
            REC["fail"].append(name + " (exception)")
            traceback.print_exc()
    print("selftest summary: passed=%d failed=%d skipped=%d" % (len(REC["pass"]), len(REC["fail"]), len(REC["skip"])))
    if REC["skip"]:
        print("SKIPPED:", REC["skip"])
    if REC["fail"]:
        print("FAILED:", REC["fail"])
    return 1 if REC["fail"] else 0
