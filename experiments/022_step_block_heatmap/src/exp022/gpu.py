"""GPU side of 022 (also runs on CPU with toy models in selftest): the three rollout modes with the hidden state of every predictor node, the four pre-measurement
checks that need the model, and the per-model extraction. Reuses 004 deep.ee_forward / exit_out (nodes), 002 model_io (load, encode, rollout, acts) and probes.pool
(fp16 cast, float32 patch mean) unmodified. Nothing here interprets anything."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, MODES, NODES


# ------------------------------------------------------------------------------------------------ nodes and one rollout mode
def node_list(predictor, x):
    """x (N, P, D) one context frame -> [h0 (after pos embedding), h1..h6 (block outputs), out (transformer.norm(h6))], each (N, P, D). 004 deep.ee_forward / exit_out."""
    from exp004 import deep as DP
    hid = DP.ee_forward(predictor, x)
    return hid + [DP.exit_out(predictor, hid[-1])]


def pool_z(t, d_vis):
    """(N,P,D) -> (N,d_vis) float32: z part (first d_vis dims), fp16 cast, float32 patch mean (exp002 probes.pool, same as 006)."""
    from exp002 import probes as PR
    return PR.pool(t[..., :d_vis].half().cpu().numpy())


def layout(model, d_vis, D):
    """Slices of the proprio and action parts of the 404-d latent: z = [visual d_vis | proprio (proprio_dim = emb * repeat) | action (action_dim = emb * repeat)]
    (thread0 models/visual_world_model.py encode, concat_dim 1)."""
    pd, ad = int(model.proprio_dim), int(model.action_dim)
    if d_vis + pd + ad != D:
        raise RuntimeError("latent dim %d != visual %d + proprio %d + action %d" % (D, d_vis, pd, ad))
    return {"proprio": slice(d_vis, d_vis + pd), "action": slice(d_vis + pd, D), "proprio_dim": pd, "action_dim": ad}


def run_mode(model, z_all, acts, mode, horizon, lay, d_vis, keep_patches=False, capture=False):
    """One rollout mode from frame 0 (num_hist 1). Returns pooled (B, horizon, n_nodes, d_vis) float32, capture dict (inputs/outs per step) or None, patches (B,horizon,P,d_vis) fp16 cpu or None.
    open_loop: context of step k = the model's own previous output with the action part replaced by the real action embedding (model.replace_actions_from_z), as exp002 model_io.rollout.
    teacher_forced: context of step k = REAL encoder latent of frame k-1. open_loop_proprio_reset: as open_loop, plus the proprio part of the previous output replaced by the real encoded proprio of frame k."""
    if mode not in MODES:
        raise ValueError(mode)
    Bn, K, P, D = z_all.shape
    pooled = None
    cap = {"inputs": [], "outs": []} if capture else None
    pat = [] if keep_patches else None
    z = z_all[:, 0:1]
    for k in range(1, horizon + 1):
        inp = z_all[:, k - 1:k] if mode == "teacher_forced" else z
        nodes = node_list(model.predictor, inp.reshape(Bn, P, D))
        if pooled is None:
            pooled = np.zeros((Bn, horizon, len(nodes), d_vis), np.float32)
        for n, h in enumerate(nodes):
            pooled[:, k - 1, n] = pool_z(h, d_vis)
        out = nodes[-1].reshape(Bn, 1, P, D)
        if capture:
            cap["inputs"].append(inp.detach().clone())
            cap["outs"].append(out.detach().clone())
        if keep_patches:
            pat.append(out[:, 0, :, :d_vis].half().cpu())
        if k < horizon:
            new = out.clone()
            if mode == "open_loop_proprio_reset":
                new[..., lay["proprio"]] = z_all[:, k:k + 1, :, lay["proprio"]]
            z = model.replace_actions_from_z(new, acts[:, k:k + 1])
    import torch
    return pooled, cap, (torch.stack(pat, 1) if keep_patches else None)


# ------------------------------------------------------------------------------------------------ checks that need the model
def _rel(a, b):
    """max |a-b| / (max |b| + 1e-12) (torch tensors); returns inf if either tensor contains non-finite values."""
    import torch
    af, bf = a.float(), b.float()
    if not (bool(torch.isfinite(af).all().item()) and bool(torch.isfinite(bf).all().item())):
        return float("inf")
    return float((af - bf).abs().max().item()) / (float(bf.abs().max().item()) + 1e-12)


def _wmax(cur, val):
    return float("nan") if (np.isnan(cur) or np.isnan(val)) else max(float(cur), float(val))


def model_checks(model, z_all, acts, lay, d_vis, horizon, cfg, caps, pooled_by_mode):
    """Checks 1, 2 and 3 on one batch. caps: {mode: capture dict}; pooled_by_mode: {mode: (B,horizon,nodes,d)}. Raises CheckFailed when a tolerance is exceeded; returns the measured numbers."""
    import torch
    from exp002 import model_io as M
    tol = cfg["checks"]
    res = {}
    ol = caps["open_loop"]
    # check 1: out node == model.predict (step 1) and == exp002 model_io.rollout (all steps, visual part)
    ref1 = model.predict(z_all[:, 0:1])
    res["check1_out_vs_predict_rel_step1"] = _rel(ol["outs"][0], ref1)
    roll = M.rollout(model, z_all, acts, 0, horizon, 1)                                    # (B,horizon,P,d_vis)
    mine = torch.cat([o[:, :, :, :d_vis] for o in ol["outs"]], 1)
    res["check1_out_vs_rollout_rel_all_steps"] = _rel(mine, roll)
    res["check1_tol"] = tol["out_vs_predict_rel_tol"]
    c1_a, c1_b = res["check1_out_vs_predict_rel_step1"], res["check1_out_vs_rollout_rel_all_steps"]
    res["check1_pass"] = bool(np.isfinite(c1_a) and np.isfinite(c1_b) and c1_a <= tol["out_vs_predict_rel_tol"] and c1_b <= tol["out_vs_predict_rel_tol"])
    # check 2: step boundary identity, every mode, k = 2..horizon
    worst = {}
    for mode in MODES:
        c = caps[mode]
        wv = wa = wp = 0.0
        for k in range(2, horizon + 1):
            inp, prev = c["inputs"][k - 1], c["outs"][k - 2]
            if mode == "teacher_forced":
                wv = _wmax(wv, _rel(inp[..., :d_vis], z_all[:, k - 1:k, :, :d_vis]))
            else:
                wv = _wmax(wv, _rel(inp[..., :d_vis], prev[..., :d_vis]))
            # action part = real action embedding of frame k-1 in every mode; proprio part = previous output (open_loop), real encoding (teacher_forced, proprio_reset)
            wa = _wmax(wa, _rel(inp[..., lay["action"]], z_all[:, k - 1:k, :, lay["action"]]))
            ref_p = prev[..., lay["proprio"]] if mode == "open_loop" else z_all[:, k - 1:k, :, lay["proprio"]]
            wp = _wmax(wp, _rel(inp[..., lay["proprio"]], ref_p))
        worst[mode] = {"visual_rel": wv, "action_rel": wa, "proprio_rel": wp}
    res["check2_worst_rel_by_mode"] = worst
    res["check2_tol"] = tol["step_boundary_rel_tol"]
    res["check2_pass"] = bool(all(np.isfinite(v) and v <= tol["step_boundary_rel_tol"] for w in worst.values() for v in w.values()))
    # check 3: step 1 of the three modes is the same latent (all nodes, pooled)
    tf0 = pooled_by_mode["teacher_forced"][:, 0]
    if not all(np.isfinite(pooled_by_mode[m][:, 0]).all() for m in MODES):
        d = float("inf")
    else:
        d = max(float(np.abs(pooled_by_mode[m][:, 0] - tf0).max()) for m in MODES)
    res["check3_step1_max_abs_diff_batch0"] = d
    res["check3_tol"] = tol["step1_ol_eq_tf_abs_tol"]
    res["check3_pass"] = bool(np.isfinite(d) and d <= tol["step1_ol_eq_tf_abs_tol"])
    return res


# ------------------------------------------------------------------------------------------------ cache access (torch free)
def load_cache(data_dir):
    d = Path(data_dir)
    if not (d / "DONE").exists():
        raise FileNotFoundError("%s/DONE missing (002 cache or mini cache)" % d)
    out = {n: np.load(d / (n + ".npy"), mmap_mode="r") for n in ("frames_u8", "tokens_dino", "actions_raw")}
    out["rows"] = B.read_json(d / "episodes.json")
    out["meta"] = B.read_json(d / "meta.json")
    return out


def spatial_rows(cfg, rows):
    """Cache row indices of the test episodes used for the patch maps: levels cfg.spatial_maps.levels, rank_in_level in episodes_rank_in_level (level order, then rank)."""
    sm = cfg["spatial_maps"]
    sel = []
    for lv in sm["levels"]:
        for rk in sm["episodes_rank_in_level"]:
            idx = [i for i, r in enumerate(rows) if r["part"] == "test" and r["level"] == lv and int(r["rank_in_level"]) == int(rk)]
            if len(idx) != 1:
                raise RuntimeError("spatial map episode level %s rank %s: %d candidates" % (lv, rk, len(idx)))
            sel.append(idx[0])
    return sel


def downscale_frames(fr, px):
    """(n,13,224,224,3) uint8 -> (n,13,px,px,3) uint8 by block mean (224 must be a multiple of px)."""
    n, K, H, W, C = fr.shape
    f = H // px
    if f * px != H:
        raise ValueError("frame size %d not a multiple of %d" % (H, px))
    x = fr.reshape(n, K, px, f, px, f, C).astype(np.float32).mean((3, 5))
    return np.rint(x).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ per-model extraction
def extract_run(cfg, cfg2, paths, run, dev, C, out_dir, smoke_stats=None, d_vis=None, model_bundle=None, write=True):
    """Extraction of one model for all cache rows (probe-training rows first, then test rows). Writes pooled.npy (E,3,12,8,d) float32, spatial.npz (train_seed rows only), meta.json, DONE.
    model_bundle=(model, tcfg, epoch, fp, mean, std) lets selftest inject a toy model."""
    import torch
    from exp002 import model_io as M
    d_vis = int(d_vis or M.D_VIS)
    out_dir = Path(out_dir)
    horizon = int(cfg["horizon"])
    t_load = time.time()
    if model_bundle is None:
        rdir = Path(paths["train"]) / run
        model, tcfg, ep = M.load_world_model(paths["acwm_src"], rdir, dev)
        fp = M.encoder_fingerprint(model.encoder)
        if fp != C["meta"]["encoder_fingerprint"]:
            raise RuntimeError("encoder of %s differs from the cache encoder" % run)
        assert int(tcfg.num_hist) == 1 and int(tcfg.frameskip) == 5 and bool(tcfg.normalize_action) and int(tcfg.concat_dim) == 1, "extract assumes num_hist 1, frameskip 5, normalize_action, concat_dim 1"
        st = B.read_json(paths["action_stats"])[run]
        mean, std = torch.as_tensor(st["mean"], dtype=torch.float32), torch.as_tensor(st["std"], dtype=torch.float32)
        ck_bytes = (rdir / "checkpoints" / "model_latest.pth").stat().st_size
    else:
        model, tcfg, ep, fp, mean, std = model_bundle
        ck_bytes = None
    from exp004 import deep as DP
    L = M.n_blocks(model)
    if L + 2 != len(NODES):
        raise RuntimeError("predictor has %d blocks, expected %d (nodes %s)" % (L, len(NODES) - 2, NODES))
    rows = C["rows"]
    E = len(rows)
    Etr = sum(1 for r in rows if r["part"] == "train")
    bs = int(cfg["impl"]["batch_episodes"])
    seed = int(run.rsplit("_s", 1)[1])
    want_sp = bool(cfg["spatial_maps"]["enabled"]) and seed == int(cfg["spatial_maps"]["train_seed"])
    sp_idx = spatial_rows(cfg, rows) if want_sp else []
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "pooled.npy.partial"
    pooled = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(E, len(MODES), horizon, len(NODES), d_vis))
    sp = {"enc": [], "tf": [], "ol": [], "frames": [], "rows": []}
    load_s = time.time() - t_load
    log("extract %s: epoch %s, rows %d (train %d), batch %d, model load %.1fs, spatial rows %s" % (run, ep, E, Etr, bs, load_s, sp_idx))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    checks, t_enc, t_roll = None, [], []
    for s in range(0, E, bs):
        sl = slice(s, min(E, s + bs))
        tb = time.time()
        x = M.frames_to_float(np.asarray(C["frames_u8"][sl])).to(dev)
        raw = torch.as_tensor(np.array(C["actions_raw"][sl], copy=True))
        acts = M.acts_from_raw(raw, mean, std).to(dev)
        with torch.no_grad():
            z_all = M.encode_batch(model, x, acts)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            te = time.time()
            if s == 0:
                lay = layout(model, d_vis, z_all.shape[-1])
                log("latent layout: visual %d, proprio %s (dim %d), action %s (dim %d)" % (d_vis, lay["proprio"], lay["proprio_dim"], lay["action"], lay["action_dim"]))
            in_sp = [i for i in sp_idx if sl.start <= i < sl.stop]
            caps, pbm, pat = {}, {}, {}
            for m_i, mode in enumerate(MODES):
                kp = bool(in_sp) and mode in ("open_loop", "teacher_forced")
                pooled_b, cap, patches = run_mode(model, z_all, acts, mode, horizon, lay, d_vis, keep_patches=kp, capture=(s == 0))
                pooled[sl, m_i] = pooled_b
                pbm[mode] = pooled_b
                if cap is not None:
                    caps[mode] = cap
                if kp:
                    pat[mode] = patches
            if s == 0:
                checks = model_checks(model, z_all, acts, lay, d_vis, horizon, cfg, caps, pbm)
                log("checks on batch 0: %s" % checks)
                if not (checks["check1_pass"] and checks["check2_pass"] and checks["check3_pass"]):
                    raise B.CheckFailed("pre-measurement check failed on batch 0 (no result written): %s" % checks)
            if in_sp:
                for i in in_sp:
                    j = i - sl.start
                    sp["rows"].append(i)
                    sp["enc"].append(z_all[j, :, :, :d_vis].half().cpu().numpy())
                    sp["tf"].append(pat["teacher_forced"][j].numpy())
                    sp["ol"].append(pat["open_loop"][j].numpy())
                    sp["frames"].append(downscale_frames(np.asarray(C["frames_u8"][i])[None], int(cfg["impl"]["spatial_image_px"]))[0])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_enc.append(te - tb)
        t_roll.append(time.time() - te)
        if (s // bs) % 20 == 0:
            log("extract %s %d/%d (%.0fs)" % (run, sl.stop, E, time.time() - t0))
    elapsed = time.time() - t0
    pooled.flush()
    d3 = float(max(np.abs(pooled[:, m, 0] - pooled[:, 1, 0]).max() for m in range(len(MODES))))
    checks["check3_step1_max_abs_diff_all_rows"] = d3
    checks["check3_pass_all_rows"] = bool(d3 <= cfg["checks"]["step1_ol_eq_tf_abs_tol"])
    if not checks["check3_pass_all_rows"]:
        raise B.CheckFailed("check 3 failed over all rows: max |OL - TF| at step 1 = %g" % d3)
    peak = float(torch.cuda.max_memory_allocated()) / 2 ** 30 if dev.type == "cuda" else None
    meta = {"run": run, "epoch": ep, "n_rows": E, "n_train_rows": Etr, "batch_episodes": bs, "horizon": horizon, "modes": MODES, "nodes": NODES, "d_vis": d_vis,
            "layout": {"proprio": [lay["proprio"].start, lay["proprio"].stop], "action": [lay["action"].start, lay["action"].stop], "proprio_dim": lay["proprio_dim"], "action_dim": lay["action_dim"]},
            "encoder_fingerprint": fp, "checks": checks, "elapsed_s": elapsed, "model_load_s": load_s, "batch_seconds_encode_median": float(np.median(t_enc)), "batch_seconds_modes_median": float(np.median(t_roll)),
            "batches": len(t_roll), "peak_cuda_mem_gib": peak, "device": str(dev), "finished": time.strftime("%F %T"), "checkpoint_bytes": ck_bytes, "spatial_rows": sp["rows"],
            "pooled_shape": list(pooled.shape), "pooled_dtype": "float32"}
    if smoke_stats is not None:
        smoke_stats.update(meta)
    if write:
        arr_final = out_dir / "pooled.npy"
        del pooled
        import os
        os.replace(tmp, arr_final)
        if want_sp:
            np.savez_compressed(out_dir / "spatial.npz", rows=np.array(sp["rows"]), enc=np.stack(sp["enc"]), tf=np.stack(sp["tf"]), ol=np.stack(sp["ol"]), frames=np.stack(sp["frames"]))
        B.write_json(meta, out_dir / "meta.json")
        (out_dir / "DONE").write_text("ok\n")
    return meta
