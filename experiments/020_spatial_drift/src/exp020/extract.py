"""GPU stage: for ONE checkpoint, 12-step open-loop (two proprio modes), 1-step teacher forcing, a noise baseline and real tokens are read by the readouts ON THE FLY.
Nothing but per-patch scalars, areas and norms is stored (the predicted tokens themselves are never saved: 6 models x 900 x 12 x 196 x 384 float32 would be about 19.5 GB per mode).
Model interface (branch VWorldModel or a stand-in): predict, replace_actions_from_z, encode_proprio, encode_act, proprio_encoder, decoder, proprio_dim, action_dim, num_*_repeat."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import base as B
from .base import log, read_json, write_json, K_FRAMES, HORIZON, P_TOK, D_VIS
from . import calib as CB
from . import readouts as RO


class Context:
    """Everything that does not depend on the model: cache arrays, coverage, eval selection, folds."""

    def __init__(self, cfg, cfg2, paths, smoke):
        td = B.tokens_dir(paths)
        self.cfg, self.cfg2, self.smoke = cfg, cfg2, smoke
        self.rows = read_json(td / "episodes.json")
        self.meta = read_json(td / "meta.json")
        self.tokens = np.load(td / "tokens_dino.npy", mmap_mode="r")
        self.frames = np.load(td / "frames_u8.npy", mmap_mode="r")
        self.actions = np.load(td / "actions_raw.npy", mmap_mode="r")
        self.mask_feat = np.load(td / "mask_feat.npy", mmap_mode="r")
        self.cov = np.load(B.cache020_dir(paths, smoke) / "cov.npy", mmap_mode="r")
        self.params_path = B.cache020_dir(paths, smoke) / "readout_params.npz"
        self.fold = B.fold_of(self.rows)
        self.levels = list(cfg["levels"])
        self.ratio = cfg2["data_impl"]["area_ratio"]
        self.eval_idx = select_eval(cfg, self.rows, smoke)

    def level_of(self, i):
        return self.rows[i]["level"]


def select_eval(cfg, rows, smoke):
    """Row indices of the evaluated episodes: all part=test rows (cache order), or the smoke list [(level, rank_in_level)]."""
    test = [i for i, r in enumerate(rows) if r["part"] == "test"]
    if not smoke:
        return np.array(test, dtype=np.int64)
    want = [(l, int(k)) for l, k in cfg["smoke"]["eval_episodes"]]
    out = []
    for l, k in want:
        m = [i for i in test if rows[i]["level"] == l and rows[i]["rank_in_level"] == k]
        assert len(m) == 1, "smoke episode %s/%d not found in the mini cache" % (l, k)
        out.append(m[0])
    return np.array(out, dtype=np.int64)


def load_actions_stats(paths, cfg, cond, seed):
    d = read_json(Path(paths["data"]) / "action_stats.json")
    rn = B.run_name(cfg, cond, seed)
    if rn not in d:
        raise KeyError("data/action_stats.json lacks %s (run: python run.py stats ...)" % rn)
    return d[rn]


def load_model(cfg, cfg2, paths, cond, seed, device, ctx):
    from exp002 import model_io as M
    rd = B.run_dir(paths, cfg, cond, seed)
    model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, device, epoch=None)
    assert int(tcfg.num_hist) == 1 and int(tcfg.frameskip) == 5, "extract assumes num_hist=1, frameskip=5"
    assert bool(tcfg.normalize_action), "normalize_action must be true (ManifestDataset in training)"
    assert getattr(model, "decoder", None) is not None, "no decoder in the checkpoint of %s" % rd
    fp = M.encoder_fingerprint(model.encoder)
    assert fp == ctx.meta["encoder_fingerprint"], "encoder differs from the token cache (%s vs %s)" % (fp[:12], ctx.meta["encoder_fingerprint"][:12])
    return model, tcfg, ep, fp


# ------------------------------------------------------------------------------------------------ pieces
def make_acts(ctx, idx, st):
    import torch
    from exp002 import model_io as M
    raw = torch.as_tensor(np.asarray(ctx.actions[idx]), dtype=torch.float32)
    return M.acts_from_raw(raw, torch.as_tensor(st["mean"], dtype=torch.float32), torch.as_tensor(st["std"], dtype=torch.float32))


@torch.no_grad()
def tf1_preds(model, z_all):
    """1-step teacher-forced predictions of frames 1..12 from the REAL z_f (with its true proprio/action channels), input history 1."""
    out = [model.predict(z_all[:, f:f + 1])[:, 0, :, :D_VIS] for f in range(HORIZON)]
    return torch.stack(out, 1)


def verify_inputs(model, ctx, idx, acts, dev, n=2):
    """Assert file-content assumptions on the first n evaluated episodes: (1) frames_u8 -> encoder reproduces tokens_dino (fp16 storage), (2) build_z == model.encode on all channels."""
    import torch
    from exp002 import model_io as M
    from exp018 import evalcore as EC
    ii = idx[:n]
    fr = M.frames_to_float(np.asarray(ctx.frames[ii])).to(dev)
    ac = acts[:n].to(dev)
    with torch.no_grad():
        z_enc = M.encode_batch(model, fr, ac)
        vt = torch.as_tensor(np.asarray(ctx.tokens[ii]), dtype=torch.float32, device=dev)
        z_b = EC.build_z(model, vt, ac, torch.zeros(vt.shape[:2], device=dev))
    rel = float((z_enc[..., :D_VIS] - vt).norm() / vt.norm())
    other = float((z_enc[..., D_VIS:] - z_b[..., D_VIS:]).abs().max())
    assert rel < 5e-3, "re-encoded frames do not reproduce the cached tokens (relative error %.3g)" % rel
    assert other < 1e-4, "build_z proprio/action channels differ from model.encode (max abs %.3g)" % other
    return {"encode_vs_cache_relative_error": rel, "build_z_vs_encode_max_abs_other_channels": other}


@torch.no_grad()
def rollout_errors(model, ctx, rows_idx, st, dev, cfg, bs):
    """Open-loop errors (zhat_k - z_k) (n,12,196,384) float32 of the given cache rows in the configured error mode (C3 source)."""
    import torch
    from exp018 import evalcore as EC
    reset = cfg["calibration"]["error_mode"] == "ol_reset"
    acts = make_acts(ctx, rows_idx, st)
    out = np.zeros((len(rows_idx), HORIZON, P_TOK, D_VIS), np.float32)
    for a in range(0, len(rows_idx), bs):
        sl = slice(a, min(len(rows_idx), a + bs))
        vt = torch.as_tensor(np.asarray(ctx.tokens[rows_idx[sl]]), dtype=torch.float32, device=dev)
        ac = acts[sl].to(dev)
        c0 = torch.zeros(vt.shape[0], device=dev)
        z_all = EC.build_z(model, vt, ac, c0[:, None].expand(-1, K_FRAMES))
        pred = EC.open_loop(model, z_all, ac, c0, horizon=HORIZON, reset=reset)
        out[sl] = (pred - vt[:, 1:]).cpu().numpy()
    return out


def noise_like(vt, err_fb, gen):
    """Real tokens of frames 1..12 + isotropic Gaussian noise whose patch-mean norm equals the patch-mean norm of err_fb for every (episode, frame)."""
    import torch
    n = torch.randn(err_fb.shape, generator=gen, device="cpu").to(err_fb.device)
    nn = n.norm(dim=-1).mean(-1, keepdim=True)                      # (B,12,1)
    m = err_fb.norm(dim=-1).mean(-1, keepdim=True)
    return vt[:, 1:] + n * (m / nn.clamp_min(1e-12))[..., None]


class Timer:
    def __init__(self):
        self.t = {}

    def tic(self, name, dev=None):
        import torch
        if dev is not None and dev.type == "cuda":
            torch.cuda.synchronize()
        self.t[name] = self.t.get(name, 0.0) - time.time()

    def toc(self, name, dev=None):
        import torch
        if dev is not None and dev.type == "cuda":
            torch.cuda.synchronize()
        self.t[name] += time.time()


# ------------------------------------------------------------------------------------------------ main extraction of one model
@torch.no_grad()
def extract_model(model, ctx, st, ro, cfg, dev, tag=""):
    """Returns (arrays dict, meta dict). ro = readouts.ReadoutSet. st = action statistics {mean,std}."""
    import torch
    from exp018 import evalcore as EC
    E, idx = len(ctx.eval_idx), ctx.eval_idx
    bs = int(cfg["extract"]["batch_episodes"])
    tm = Timer()
    names = ro.names()
    pnames = [n for n in names if n != "rd"]
    modes = list(cfg["modes"]["all"])
    acts = make_acts(ctx, idx, st)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    facts = verify_inputs(model, ctx, idx, acts, dev)
    A = {}
    for n in names:
        A["area__%s__real" % n] = np.full((E, K_FRAMES), np.nan)
        for m in modes:
            A["area__%s__%s" % (n, m)] = np.full((E, HORIZON), np.nan)
    for n in pnames:
        A["score__%s__real" % n] = np.zeros((E, K_FRAMES, P_TOK), np.float16)
        for m in modes:
            A["score__%s__%s" % (n, m)] = np.zeros((E, HORIZON, P_TOK), np.float16)
    for m in modes:
        A["err__%s" % m] = np.zeros((E, HORIZON, P_TOK), np.float16)
        if m != "tf1":
            A["dz__%s" % m] = np.zeros((E, HORIZON, P_TOK), np.float16)
    A["dz__real"] = np.zeros((E, HORIZON, P_TOK), np.float16)
    gen = torch.Generator().manual_seed(int(cfg["extract"]["noise_seed"]))
    sf_all = torch.as_tensor(1 - ctx.fold[idx], dtype=torch.long)
    t_total = time.time()
    for a in range(0, E, bs):
        sl = slice(a, min(E, a + bs))
        Bn = sl.stop - sl.start
        vt = torch.as_tensor(np.asarray(ctx.tokens[idx[sl]]), dtype=torch.float32, device=dev)
        ac = acts[sl].to(dev)
        c0 = torch.zeros(Bn, device=dev)
        sf = sf_all[sl].to(dev)
        z_all = EC.build_z(model, vt, ac, c0[:, None].expand(-1, K_FRAMES))
        tm.tic("real_readouts", dev)
        r = ro.read_all(vt.reshape(Bn * K_FRAMES, P_TOK, D_VIS), sf.repeat_interleave(K_FRAMES))
        for n, v in r.items():
            A["area__%s__real" % n][sl] = v["area"].reshape(Bn, K_FRAMES)
            if v["score"] is not None:
                A["score__%s__real" % n][sl] = v["score"].reshape(Bn, K_FRAMES, P_TOK).astype(np.float16)
        tm.toc("real_readouts", dev)
        A["dz__real"][sl] = (vt[:, 1:] - vt[:, :-1]).norm(dim=-1).cpu().numpy().astype(np.float16)
        preds = {}
        tm.tic("rollout", dev)
        preds["ol_feedback"] = EC.open_loop(model, z_all, ac, c0, horizon=HORIZON, reset=False)
        preds["ol_reset"] = EC.open_loop(model, z_all, ac, c0, horizon=HORIZON, reset=True)
        preds["tf1"] = tf1_preds(model, z_all)
        preds["noise"] = noise_like(vt, preds["ol_feedback"] - vt[:, 1:], gen)
        tm.toc("rollout", dev)
        for m in modes:
            p = preds[m]
            A["err__%s" % m][sl] = (p - vt[:, 1:]).norm(dim=-1).cpu().numpy().astype(np.float16)
            if m != "tf1":
                prev = torch.cat([vt[:, :1], p[:, :-1]], 1)
                A["dz__%s" % m][sl] = (p - prev).norm(dim=-1).cpu().numpy().astype(np.float16)
            tm.tic("readouts_" + m, dev)
            use = [n for n in names if not (m == "noise" and n == "rd")]          # the noise baseline is not decoded (cost)
            rr = ro.read_all(p.reshape(Bn * HORIZON, P_TOK, D_VIS), sf.repeat_interleave(HORIZON), names=use)
            for n, v in rr.items():
                A["area__%s__%s" % (n, m)][sl] = v["area"].reshape(Bn, HORIZON)
                if v["score"] is not None:
                    A["score__%s__%s" % (n, m)][sl] = v["score"].reshape(Bn, HORIZON, P_TOK).astype(np.float16)
            tm.toc("readouts_" + m, dev)
        log("%s extracted %d/%d (%.0fs)" % (tag, sl.stop, E, time.time() - t_total))
    t_main = time.time() - t_total
    # ---------------------------------------------------------------- calibration C2 / C3 (known answers)
    t0 = time.time()
    cal, cal_meta = calibration(model, ctx, st, ro, cfg, dev, bs, tm)
    A.update(cal)
    t_cal = time.time() - t0
    meta = {"E": int(E), "seconds_main_loop": t_main, "seconds_calibration": t_cal, "timers": tm.t, "verify_inputs": facts, "calibration": cal_meta, "readouts": names,
            "modes": modes, "seconds_per_episode_main": t_main / max(E, 1)}
    if dev.type == "cuda":
        meta["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    A["eval_idx"] = idx
    return A, meta


@torch.no_grad()
def calibration(model, ctx, st, ro, cfg, dev, bs, tm):
    import torch
    cc = cfg["calibration"]
    rows = ctx.rows
    smoke = ctx.smoke
    n_cal = int(cfg["smoke"]["n_cal_episodes"] if smoke else cc["n_cal_episodes"])
    n_err = int(cfg["smoke"]["n_err_episodes"] if smoke else cc["n_err_episodes"])
    theta = cfg["regions"]["cov_threshold"]
    ind_rows = [i for i, r in enumerate(rows) if r["part"] == "test" and r["level"] == "ind" and r["rank_in_level"] < n_err]
    assert len(ind_rows) > 0, "no ind test rows for the C3 error source"
    tm.tic("cal_errors", dev)
    err = rollout_errors(model, ctx, np.array(ind_rows), st, dev, cfg, bs)
    tm.toc("cal_errors", dev)
    ev = set(int(i) for i in ctx.eval_idx)
    items = []
    for lv, kind in ((cc["erase_level"], "erase"), (cc["fill_level"], "fill")):
        eps = [i for i in ctx.eval_idx if rows[i]["level"] == lv and rows[i]["rank_in_level"] < n_cal]
        for i in eps:
            for k in cc["ks"]:
                items.append({"ep": int(i), "level": lv, "k": int(k), "kind": kind, "fold": int(ctx.fold[i])})
    if not items:
        return {}, {"n_items": 0, "note": "no calibration episodes in the evaluated set"}
    rng = np.random.RandomState(int(cc["seed"]))
    test_rows = [i for i, r in enumerate(rows) if r["part"] == "test"]
    ratio_of = lambda it: ctx.ratio[it["level"]]

    def cands(it):
        pool = [j for j in test_rows if ctx.fold[j] == it["fold"] and j != it["ep"]]
        if it["kind"] == "fill":
            pool = [j for j in pool if ctx.ratio[rows[j]["level"]] >= cc["fill_donor_min_ratio"]]
        if len(pool) > int(cc["max_donors"]):
            pool = list(rng.choice(pool, int(cc["max_donors"]), replace=False))
        return pool
    tm.tic("cal_build", dev)
    cs = CB.build_cal_set(items, lambda e, k: np.asarray(ctx.tokens[e, k], np.float32), lambda e, k: np.asarray(ctx.cov[e, k], np.float32), cands, ratio_of, err, theta,
                          cc["fill_donor_cov_min"], int(cc["seed"]))
    tm.toc("cal_build", dev)
    n = len(items)
    sf = torch.as_tensor([1 - it["fold"] for it in items], dtype=torch.long, device=dev)
    out = {"cal__dA_true": cs["dA_true"], "cal__n_replaced": cs["n_replaced"], "cal__n_region": cs["n_region"], "cal__k": np.array([it["k"] for it in items]),
           "cal__ep": np.array([it["ep"] for it in items]), "cal__level": np.array([it["level"] for it in items]), "cal__kind": np.array([it["kind"] for it in items]),
           "cal__err_ep": cs["err_ep"]}
    tm.tic("cal_readouts", dev)
    for name, key in (("A0", "z_base"), ("A_c2", "z_c2"), ("A_c3", "z_c3")):
        buf = {r: np.zeros(n) for r in ro.names()}
        for a in range(0, n, 48):
            z = torch.as_tensor(cs[key][a:a + 48], dtype=torch.float32, device=dev)
            rr = ro.read_all(z, sf[a:a + 48], with_score=False)
            for r, v in rr.items():
                buf[r][a:a + 48] = v["area"]
        for r, v in buf.items():
            out["cal__%s__%s" % (name, r)] = v
    tm.toc("cal_readouts", dev)
    meta = {"n_items": n, "n_err_episodes": int(len(ind_rows)), "error_mode": cc["error_mode"], "n_replaced_total": int(cs["n_replaced"].sum()), "n_region_total": int(cs["n_region"].sum())}
    return out, meta


def save_extract(paths, cfg, smoke, cond, seed, arrays, meta, extra):
    od = B.out_dir(paths, smoke) / "extract"
    od.mkdir(parents=True, exist_ok=True)
    rn = B.run_name(cfg, cond, seed)
    np.savez_compressed(od / (rn + ".npz"), **arrays)
    meta = dict(meta)
    meta.update(extra)
    meta["npz_bytes"] = (od / (rn + ".npz")).stat().st_size
    write_json(meta, od / (rn + ".json"))
    return od / (rn + ".npz")
