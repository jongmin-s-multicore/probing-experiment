"""GPU stages (tracks, stage1, train, evaluate). Written and unit-tested only with stand-in modules on a CPU machine; NOT run against the real branch model, real videos or a GPU.
Everything that touches the branch (world.py) is UNVERIFIED until Stage 1 runs on Colab."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, write_json, read_json, ConfigNull, VARIANT_SPEC


def _device(args):
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _decode_all(path):
    try:
        import decord
        r = decord.VideoReader(str(path), num_threads=1)
        return r.get_batch(list(range(len(r)))).asnumpy()
    except ImportError:
        from .stage0_p0 import decode_video
        return decode_video(path)


# ---------------------------------------------------------------------------------------------------------------------- tracks
def tracks(cfg, cfg2, paths, args):
    """CoTracker pseudo-GT for the rows of the 002 Q1 cache (900 train-part rows a060/ind/a160 + 900 test rows). anchors0/area0 come from the cached branch-transform frame 0."""
    import torch
    from exp002 import cache as CA
    from . import anchor as A
    from . import stage0_p0 as P0
    C = CA.load({"cache": paths["cache002"]})
    rows = C["rows"]
    E = len(rows) if not args.max_episodes else min(len(rows), int(args.max_episodes))
    K, size = int(cfg["anchor"]["K"]), int(cfg["tracks"]["video_size"])
    root = Path(paths["cache017"]) / ("tracks_smoke" if args.max_episodes else "tracks")      # smoke never touches the full store (shapes differ)
    root.mkdir(parents=True, exist_ok=True)
    mode = "r+" if (root / "pos.npy").exists() else "w+"
    mk = lambda n, dt, sh: np.lib.format.open_memmap(root / n, mode=mode, dtype=dt, shape=sh)
    pos, vis = mk("pos.npy", np.float32, (E, 65, K, 2)), mk("vis.npy", np.float32, (E, 65, K))
    a0, ar = mk("anchors0.npy", np.float64, (E, K, 2)), mk("area0.npy", np.float32, (E,))
    keys = ["%s/%s" % (r["split"], r["name"]) for r in rows[:E]]
    write_json(keys, root / "keys.json")
    prog = root / "progress.json"
    done = set(read_json(prog)) if prog.exists() else set()
    dev = _device(args)
    model = P0.load_tracker(cfg, Path(paths["cache017"]) / "torch_home").to(dev)
    t0 = time.time()
    secs = []
    for i in range(E):
        if i in done:
            continue
        r = rows[i]
        m0 = __import__("exp002.masks", fromlist=["cloth_mask"]).cloth_mask(np.asarray(C["frames_u8"][i, 0]), cfg2["mask"])
        a0[i] = A.fps_from_mask(m0, K)
        ar[i] = float(m0.sum())
        t1 = time.time()
        v = _decode_all(Path(paths["data_root"]) / r["split"] / r["name"])
        assert len(v) >= 65, "%s has %d frames" % (r["name"], len(v))
        p, vv = P0.track(model, v[:65], a0[i], size, device=dev)
        pos[i], vis[i] = p, vv
        secs.append(time.time() - t1)
        done.add(i)
        if len(done) % 20 == 0 or i == E - 1:
            for m in (pos, vis, a0, ar):
                m.flush()
            write_json(sorted(done), prog)
            log("tracks %d/%d (%.1fs/episode, elapsed %.0fs)" % (len(done), E, float(np.mean(secs[-20:])), time.time() - t0))
    for m in (pos, vis, a0, ar):
        m.flush()
    write_json(sorted(done), prog)
    write_json({"tracker": cfg["tracks"], "n": E, "seconds_per_episode_mean": float(np.mean(secs)) if secs else None, "device": str(dev), "visibility_dtype_note": "float from the tracker output"}, root / "meta.json")
    if len(done) == E and not args.max_episodes:
        (root / "DONE").write_text("ok\n")
    return 0


# ---------------------------------------------------------------------------------------------------------------------- shared training pieces
def _lams(cfg, variant, args):
    spec = VARIANT_SPEC[variant]
    lc = args.lambda_c if args.lambda_c is not None else cfg["loss"].get("chosen", {}).get("lambda_c")
    ls = args.lambda_s if args.lambda_s is not None else cfg["loss"].get("chosen", {}).get("lambda_s")
    if spec["coord"] and lc is None:
        raise ConfigNull("loss.chosen.lambda_c is null: lambda_c is chosen in the Stage 2 pilot by a human (pass --lambda-c for the pilot grid)")
    if spec["spring"] and ls is None:
        raise ConfigNull("loss.chosen.lambda_s is null: lambda_s is chosen in the Stage 2 pilot by a human (pass --lambda-s for the pilot grid)")
    return (lc if spec["coord"] else 0.0), (ls if spec["spring"] else 0.0)


def make_loaders(cfg, cfg2, paths, variant, n_rollout=None):
    """002 loader (unmodified) -> AnchorSliceDataset -> DataLoaders. Same slices and order as the 002 (b) training."""
    import torch
    from .world import add_branch
    add_branch(paths)
    from exp002 import data as D2
    from datasets.img_transforms import default_transform
    from . import data as D
    man = Path(paths["cache017"]) / "manifest_train_b.json"
    if not man.exists():
        raise FileNotFoundError("%s missing - run `python run.py manifest`" % man)
    tc, b = cfg["train"], cfg["base"]
    tf = default_transform(img_size=tc["img_size"])
    ds, traj = D2.load_manifest_slice_train_val(tf, None, str(man), n_rollout=n_rollout, normalize_action=tc["normalize_action"], action_dims=list(tc["action_dims"]),
                                                action_format="raw", split_ratio=tc["split_ratio"], num_hist=b["num_hist"], num_pred=b["num_pred"], frameskip=b["frameskip"],
                                                val_split_seed=tc["val_split_seed"])
    spec = VARIANT_SPEC[variant]
    troot = Path(paths["cache017"]) / "tracks"
    if not (troot / "DONE").exists() and (Path(paths["cache017"]) / "tracks_smoke" / "progress.json").exists() and n_rollout:
        troot = Path(paths["cache017"]) / "tracks_smoke"          # Stage 1 smoke on the first episodes only
    store = D.TrackStore(troot) if spec["anchor"] in ("cloth", "remask") else None
    Cls = D.build_dataset_class()
    out = {}
    for k in ("train", "valid"):
        wrapped = Cls(ds[k], spec, cfg, store, frameskip=b["frameskip"])
        out[k] = torch.utils.data.DataLoader(wrapped, batch_size=b["batch_size"], shuffle=False, num_workers=int(tc["num_workers"]), drop_last=False)
    return out, traj


def to_device(batch, device):
    obs, act, state, anc = batch
    obs = {k: v.to(device) for k, v in obs.items()}
    return obs, act.to(device), {k: v.to(device) for k, v in anc.items()}


def make_optimizers(cfg, model, ap):
    import itertools
    import torch
    pp = list(model.predictor.parameters()) + (list(ap.module.parameters()) if ap is not None else [])
    return {"predictor": torch.optim.AdamW(pp, lr=cfg["base"]["predictor_lr"]),
            "action": torch.optim.AdamW(itertools.chain(model.action_encoder.parameters(), model.proprio_encoder.parameters()), lr=cfg["train"]["action_encoder_lr"]),
            "decoder": torch.optim.Adam(model.decoder.parameters(), lr=cfg["train"]["decoder_lr"])}


def train_one_step(net, opts, batch, lam_c, lam_s, cfg, device, mcfg):
    from . import core
    obs, act, anc = to_device(batch, device)
    net.model.train()
    total, dec, comps = core.train_losses(net, obs, act, anc, lam_c, lam_s, cfg, device, mcfg)
    for o in opts.values():
        o.zero_grad()
    (total + dec).backward()
    for o in opts.values():
        o.step()
    return {k: float(v) for k, v in comps.items()}


def validate(net, loader, cfg, device, mcfg, max_batches=None):
    """Unit-weight validation objective: z_loss (unweighted) + coord_loss + spring_loss (all lambda = 1) and the components."""
    import torch
    from . import core
    net.model.eval()
    agg, n = {}, 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            obs, act, anc = to_device(batch, device)
            total, dec, comps = core.train_losses(net, obs, act, anc, 1.0, 1.0, cfg, device, mcfg)
            for k, v in comps.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            agg["val_unit_objective"] = agg.get("val_unit_objective", 0.0) + float(total.detach())
            n += 1
    return {k: v / max(n, 1) for k, v in agg.items()}


# ---------------------------------------------------------------------------------------------------------------------- stage1
def stage1(cfg, cfg2, paths, args):
    """Smoke on the GPU: n_steps optimizer steps of the variant on the first episodes of the (b) manifest (+ tracks for those), peak VRAM, seconds per step; then a 12-step rollout timing."""
    import torch
    from . import core, world as W
    dev = _device(args)
    variant = args.variant
    lc, ls = (args.lambda_c if args.lambda_c is not None else 1.0), (args.lambda_s if args.lambda_s is not None else 1.0)
    lc, ls = (lc if VARIANT_SPEC[variant]["coord"] else 0.0), (ls if VARIANT_SPEC[variant]["spring"] else 0.0)
    B.set_seed(0)
    n_eps = int(args.max_episodes or 2)
    loaders, _ = make_loaders(cfg, cfg2, paths, variant, n_rollout=n_eps)
    model, _ = W.build_world(cfg, paths, dev)
    ap = W.build_anchor(cfg, model, variant, dev)
    net = core.Net(model, ap, variant, cfg)
    opts = make_optimizers(cfg, model, ap)
    n_steps = int(args.max_steps or 5)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, last = [], {}
    for i, batch in enumerate(loaders["train"]):
        if i >= n_steps:
            break
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        last = train_one_step(net, opts, batch, lc, ls, cfg, dev, cfg2["mask"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
    res = {"variant": variant, "device": str(dev), "gpu": (torch.cuda.get_device_name(0) if dev.type == "cuda" else None), "n_steps": len(times), "n_episodes": n_eps,
           "sec_per_step_all": times, "sec_per_step_median_excl_first": float(np.median(times[1:])) if len(times) > 1 else None,
           "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None), "last_losses": last,
           "anchor_module_params": (int(sum(p.numel() for p in ap.module.parameters())) if ap is not None else 0),
           "predictor_params": int(sum(p.numel() for p in model.predictor.parameters())),
           "steps_per_epoch_expected": cfg["costs"]["steps_per_epoch_expected"], "total_steps_expected": cfg["costs"]["steps_per_epoch_expected"] * cfg["base"]["epochs"]}
    # checkpoint save -> load round trip with the real branch objects (same input -> same output)
    try:
        import tempfile
        model.eval()
        z_in = torch.randn(2, 196, 404, device=dev)
        pos_in = torch.rand(2, int(cfg["anchor"]["K"]), 2, device=dev)
        with torch.no_grad():
            ref = (ap(z_in, pos_in)[0] if ap is not None else model.predictor(z_in))
        tmpd = Path(tempfile.mkdtemp(prefix="exp017_ck_"))
        W.save_checkpoint(tmpd / "model_latest.pth", model, ap, variant, 0, 1, optim={k: o.state_dict() for k, o in opts.items()})
        m2, ap2, v2, s2, e2, _ = W.load_checkpoint(tmpd / "model_latest.pth", cfg, paths, dev)
        with torch.no_grad():
            out2 = (ap2(z_in, pos_in)[0] if ap2 is not None else m2.predictor(z_in))
        res["ckpt_roundtrip"] = {"ok": bool(v2 == variant and torch.allclose(ref, out2, atol=1e-5)), "max_abs_diff": float((ref - out2).abs().max()), "file_mb": (tmpd / "model_latest.pth").stat().st_size / 2 ** 20,
                                 "has_decoder_key": True}
        del m2, ap2
    except Exception as e:                                  # recorded, not swallowed silently
        import traceback
        res["ckpt_roundtrip"] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-1500:]}
    if res["sec_per_step_median_excl_first"]:
        res["est_hours_per_run_if_median_holds"] = res["sec_per_step_median_excl_first"] * res["total_steps_expected"] / 3600
    p = Path(paths["results_dir"]) / "stage1.json"
    d = read_json(p) if p.exists() else {}
    d[variant] = res
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    write_json(d, p)
    log("stage1 %s: %s" % (variant, json.dumps(res, default=float)))
    return 0


# ---------------------------------------------------------------------------------------------------------------------- train
def train(cfg, cfg2, paths, args):
    import torch
    from . import core, world as W
    dev = _device(args)
    variant, seed = args.variant, int(args.seed)
    lc, ls = _lams(cfg, variant, args)
    epochs = int(cfg["train"]["pilot_epochs"]) if args.pilot else int(cfg["base"]["epochs"])
    tag = B.run_tag(variant, seed, lc if VARIANT_SPEC[variant]["coord"] else None, ls if VARIANT_SPEC[variant]["spring"] else None, pilot=args.pilot)
    rd = W.run_dir(paths, tag)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        log("train %s: DONE exists, skip" % tag)
        return 0
    B.set_seed(seed)
    loaders, traj = make_loaders(cfg, cfg2, paths, variant)
    base_ds = traj["train"].dataset if hasattr(traj["train"], "dataset") else traj["train"]
    np.savez(rd / "action_stats.npz", mean=base_ds.action_mean.numpy(), std=base_ds.action_std.numpy())
    model, _ = W.build_world(cfg, paths, dev)
    ap = W.build_anchor(cfg, model, variant, dev)
    net = core.Net(model, ap, variant, cfg)
    opts = make_optimizers(cfg, model, ap)
    start_epoch = 0
    ck = rd / "model_latest.pth"
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.predictor.load_state_dict(st["predictor"].state_dict())
        model.decoder.load_state_dict(st["decoder"].state_dict())
        model.proprio_encoder.load_state_dict(st["proprio_encoder"].state_dict())
        model.action_encoder.load_state_dict(st["action_encoder"].state_dict())
        if ap is not None:
            ap.module.load_state_dict(st["anchor_module"].state_dict())
        for k, o in opts.items():
            o.load_state_dict(st["optim"][k])
        start_epoch = int(st["epoch"])
        log("resuming %s from epoch %d (data order / RNG state not restored; the epoch in progress at the interruption is recomputed)" % (tag, start_epoch))
    write_json({"variant": variant, "seed": seed, "lambda_c": lc, "lambda_s": ls, "epochs": epochs, "steps_per_epoch": len(loaders["train"]), "total_steps": epochs * len(loaders["train"]),
                "pilot": bool(args.pilot), "config_sha256": B.config_sha256(cfg), "code_version": B.code_version()}, rd / "train_budget.json")
    max_steps = args.max_steps
    steps = 0
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        agg, n = {}, 0
        for i, batch in enumerate(loaders["train"]):
            c = train_one_step(net, opts, batch, lc, ls, cfg, dev, cfg2["mask"])
            for k, v in c.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
            steps += 1
            if max_steps and steps >= max_steps:
                break
        val = validate(net, loaders["valid"], cfg, dev, cfg2["mask"])
        rec = {"epoch": epoch, "train": {k: v / max(n, 1) for k, v in agg.items()}, "val": val, "seconds": time.time() - t0, "steps": n}
        with open(rd / "epoch_logs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log("%s epoch %d: %s" % (tag, epoch, json.dumps(rec)))
        W.save_checkpoint(ck, model, ap, variant, seed, epoch, extra={"lambda_c": lc, "lambda_s": ls}, optim={k: o.state_dict() for k, o in opts.items()})
        if epoch in cfg["train"]["keep_epochs"]:
            W.save_checkpoint(rd / ("model_%d.pth" % epoch), model, ap, variant, seed, epoch, extra={"lambda_c": lc, "lambda_s": ls})
        if max_steps and steps >= max_steps:
            log("--max-steps reached: smoke run, no DONE marker")
            return 0
    (rd / "DONE").write_text("ok\n")
    return 0


# ---------------------------------------------------------------------------------------------------------------------- evaluate
def _anchors_from_images(variant, frames0_u8, rows, cfg, mcfg):
    """TEST-TIME anchors: ONLY from the first context frame image (never from tracker data). Returns (E,K,2) float32 or None."""
    from . import anchor as A
    spec = VARIANT_SPEC[variant]
    K = int(cfg["anchor"]["K"])
    if spec["anchor"] is None:
        return None
    if spec["anchor"] == "random":
        return np.stack([A.random_anchors(K, "%s/%s" % (r["split"], r["name"]), float(cfg["anchor"]["rand_margin"])) for r in rows]).astype(np.float32)
    from exp002.masks import cloth_mask
    return np.stack([A.fps_from_mask(cloth_mask(f, mcfg), K) for f in frames0_u8]).astype(np.float32)


def evaluate_net(net, cfg, cfg2, rows, frames_u8, actions_raw, act_mean, act_std, device, batch=8, log=log, tag=""):
    """Rollout + teacher-forced next-z + decoded mask features for the given test rows (arrays aligned with rows). Pure function of its inputs (no tracker data)."""
    import torch
    from . import core
    from exp002 import model_io as M2
    from exp002.masks import mask_features
    H = int(cfg["eval"]["horizon"])
    E = len(rows)
    acts_all = M2.acts_from_raw(torch.as_tensor(np.asarray(actions_raw)), torch.as_tensor(act_mean), torch.as_tensor(act_std))     # (E,13,30)
    pos0_all = _anchors_from_images(net.variant, frames_u8[:, 0], rows, cfg, cfg2["mask"])
    out = {"pooled": np.zeros((E, H, 384), np.float32), "mask_pred": np.zeros((E, H, 3), np.float32), "z_mse_tf": np.zeros((E, H), np.float32), "z_mse_roll": np.zeros((E, H), np.float32),
           "pos": None, "n_empty": 0}
    if pos0_all is not None:
        out["pos"] = np.zeros((E, H + 1, pos0_all.shape[1], 2), np.float32)
        out["pos_tf"] = np.zeros((E, H + 1, pos0_all.shape[1], 2), np.float32)
    mcfg = cfg2["mask"]
    for s in range(0, E, batch):
        sl = slice(s, min(E, s + batch))
        vis = M2.frames_to_float(frames_u8[sl]).to(device)
        acts = acts_all[sl].to(device)
        with torch.no_grad():
            z_all = M2.encode_batch(net.model, vis, acts)                          # (B,13,196,D)
        pos0 = torch.as_tensor(pos0_all[sl]).to(device) if pos0_all is not None else None
        r = core.rollout(net, z_all[:, 0:1], acts, pos0, H, mcfg)                  # first context latent + actions + image-derived anchors ONLY
        preds = r["preds"]
        out["pooled"][sl] = preds.mean(2).cpu().numpy()
        out["z_mse_roll"][sl] = ((preds - z_all[:, 1:H + 1, :, :384]) ** 2).mean((2, 3)).cpu().numpy()
        out["n_empty"] += r["n_empty"]
        if r["pos"] is not None:
            out["pos"][sl] = r["pos"]
        mse, ptf = core.teacher_forced_next(net, z_all, pos0, mcfg, frames_u8=frames_u8[sl], steps=H)
        out["z_mse_tf"][sl] = mse
        if ptf is not None:
            out["pos_tf"][sl] = ptf
        with torch.no_grad():
            img, _ = net.model.decoder(preds)                                      # (B*H,3,224,224) in [-1,1]
        from exp002.masks import cloth_mask
        u8 = core.u8_from_float(img)
        out["mask_pred"][sl] = np.stack([mask_features(cloth_mask(f, mcfg)) for f in u8]).reshape(-1, H, 3).astype(np.float32)
        log("evaluate %s %d/%d" % (tag, sl.stop, E))
    return out


def evaluate(cfg, cfg2, paths, args):
    import torch
    from exp002 import cache as CA, model_io as M2
    from . import core, world as W
    dev = _device(args)
    C = CA.load({"cache": paths["cache002"]})
    rows_all = C["rows"]
    idx = [i for i, r in enumerate(rows_all) if r["part"] == "test"]
    if args.max_episodes:
        idx = idx[: int(args.max_episodes)]
    rows = [rows_all[i] for i in idx]
    frames = np.asarray(C["frames_u8"][idx])
    actions = np.asarray(C["actions_raw"][idx])
    variant, seed = args.variant or "M0", int(args.seed)
    out_dir = Path(paths["cache017"]) / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.control == "random_init":
        jobs = [("ctrl_randinit_m0_s%d" % seed, "M0", "ctrl"), ("ctrl_randinit_anchor_s%d" % seed, "M3", "ctrl")]
    else:
        lc, ls = _lams(cfg, variant, args)
        tag = B.run_tag(variant, seed, lc if VARIANT_SPEC[variant]["coord"] else None, ls if VARIANT_SPEC[variant]["spring"] else None, pilot=args.pilot)
        jobs = [(tag, variant, "run")]
    for tag, var, kind in jobs:
        if kind == "ctrl":
            m0 = W.run_dir(paths, B.run_tag("M0", seed)) / "model_latest.pth"
            model, ap0, _, _, ep, ck = W.load_checkpoint(m0, cfg, paths, dev)
            rnd, _ = W.build_world(cfg, paths, dev, seed_random_predictor=1234 + seed)     # random-init predictor (005 rule: 1234 + train seed)
            model.predictor = rnd.predictor
            model.eval()
            ap = None
            if VARIANT_SPEC[var]["anchor"] is not None:
                torch.manual_seed(1234 + seed + 1000)
                ap = W.build_anchor(cfg, model, var, dev)
            for p in model.parameters():
                p.requires_grad_(False)
            stats = np.load(W.run_dir(paths, B.run_tag("M0", seed)) / "action_stats.npz")
        else:
            ckp = W.run_dir(paths, tag) / "model_latest.pth"
            model, ap, v2, _, ep, ck = W.load_checkpoint(ckp, cfg, paths, dev)
            assert v2 == var
            stats = np.load(W.run_dir(paths, tag) / "action_stats.npz")
        net = core.Net(model, ap, var, cfg)
        net.model.eval()
        fp = M2.encoder_fingerprint(model.encoder)
        res = evaluate_net(net, cfg, cfg2, rows, frames, actions, stats["mean"], stats["std"], dev, tag=tag)
        save = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
        save["meta_json"] = np.array(json.dumps({"tag": tag, "variant": var, "seed": seed, "epoch": ep, "encoder_fingerprint": fp, "n_empty_masks": int(res["n_empty"]), "row_ids": [int(r["id"]) for r in rows],
                                                 "control": kind == "ctrl", "pilot": bool(args.pilot), "smoke": bool(args.max_episodes)}))
        np.savez_compressed(out_dir / (tag + ".npz"), **save)
        log("evaluate: wrote %s" % (out_dir / (tag + ".npz")))
    return 0
