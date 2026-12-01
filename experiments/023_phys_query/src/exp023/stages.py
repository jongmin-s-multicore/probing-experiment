"""Stage implementations of experiment 023 (see run.py). torch / hydra / decord / cv2 are imported lazily inside the GPU stages."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import base as B
from . import data as D
from .base import log, read_json, write_json


def vram_peak_gb():
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None
    except Exception:
        return None


def manifests_dir(paths):
    return paths["exp"] / "manifests"


def attempts_check(cfg, paths, key):
    p = paths["results_dir"] / "attempts.json"
    d = read_json(p) if p.exists() else {}
    n = int(d.get(key, 0))
    if n >= int(cfg["run"]["max_attempts"]):
        raise RuntimeError("%s failed %d times in a row (limit %d, CLAUDE.md). Stop and report the cause from logs/. A human may delete the entry in %s." % (key, n, cfg["run"]["max_attempts"], p))
    return n


# ------------------------------------------------------------------------------------------------ check / preflight
def code_assumptions(paths):
    src = Path(paths["acwm_src"])
    out = {}
    try:
        d = (src / "datasets" / "acwm_phys_dset.py").read_text()
        out["F14_get_frames_zero_proprio"] = "torch.zeros(len(frames), 1)" in d and "proprio_dim = 1" in d
        v = (src / "models" / "visual_world_model.py").read_text()
        out["F15_z_loss_includes_proprio"] = "z_pred[:, :, :, :-self.action_dim]" in v
        out["F15_z_visual_loss_split"] = "z_pred[:, :, :, :-(self.proprio_dim + self.action_dim)]" in v
        out["F15_rollout_replaces_only_actions"] = "z[..., -self.action_dim:] = act_repeated" in v
        out["slicer_start_range"] = "for start in range(T - num_frames * frameskip + 1)" in (src / "datasets" / "traj_dset.py").read_text()
        out["split_uses_randperm_generator"] = "randperm(sum(lengths), generator=generator)" in (src / "datasets" / "traj_dset.py").read_text()
    except OSError as e:
        out["error"] = str(e)
    return out


def preflight(cfg, cfg2, paths, args):
    """Problems that stop a stage without consuming an attempt (exit 4)."""
    bad = []
    st = args.stage
    msg = B.approval_problem(cfg, st, args.smoke)
    if msg:
        bad.append(msg)
    if st in ("manifest", "cache", "train", "evaluate"):
        if st in ("manifest", "cache") and not (Path(paths["data_root"]) / "ind_test" / "metadata.pt").exists():
            bad.append("data not found: %s/ind_test/metadata.pt (set EXP023_DATA)" % paths["data_root"])
    if st in ("cache", "train", "evaluate"):
        if not (Path(paths["acwm_src"]) / "train.py").exists():
            bad.append("ACWM-Phys checkout not found: %s (set ACWM_PHYS_SRC)" % paths["acwm_src"])
        seeds = [args.seed] if args.seed is not None else [cfg["finetune_seeds"][0]]
        for s in seeds:
            if not (B.base_run_dir(paths, cfg, s) / "checkpoints" / ("%s.pth" % cfg["base"]["checkpoint"])).exists() and not args.dry_run:
                bad.append("002 (b) checkpoint missing: %s (set DINO_TRAIN)" % B.base_run_dir(paths, cfg, s))
    if st in ("cache", "train", "evaluate") and not (manifests_dir(paths) / ("train_%s.json" % ("smoke" if args.smoke else "main"))).exists():
        bad.append("manifests missing - run: python run.py manifest")
    return bad


def run_check(cfg, cfg2, paths, args):
    ok_all = True
    for name, ok, detail in B.consistency_checks(cfg, cfg2):
        log("%s %s %s" % ("OK  " if ok else "FAIL", name, detail))
        ok_all &= ok
    ca = code_assumptions(paths)
    log("code assumptions (read from %s): %s" % (paths["acwm_src"], json.dumps(ca)))
    ok_all &= all(v is True for k, v in ca.items() if k != "error") and "error" not in ca
    mk = cfg2.get("mask", {})
    okm = all(k in mk for k in ("cloth_orange", "cloth_pink"))
    log("%s 002 mask config present (cloth_orange, cloth_pink)" % ("OK  " if okm else "FAIL"))
    ok_all &= okm
    log("approved flags: %s  pilot: %s" % (cfg["approved"], cfg["pilot"]))
    return 0 if ok_all else 1


# ------------------------------------------------------------------------------------------------ manifest
def run_manifest(cfg, cfg2, paths, args):
    from exp002 import data as D2
    from exp018 import stages as S18
    levels_all = sorted(set(cfg["data"]["levels"]))
    splits = [D2.split_name(cfg2, l, "train") for l in cfg["data"]["train_levels"]] + [D2.split_name(cfg2, l, "test") for l in levels_all]
    names, _ = D2.list_episodes(paths["data_root"], splits)
    miss = [s for s in splits if s not in names]
    if miss:
        raise FileNotFoundError("splits missing under %s: %s" % (paths["data_root"], miss))
    md = manifests_dir(paths)
    for tag, n in (("main", cfg["data"]["episodes_per_level_train"]), ("smoke", cfg["data"]["smoke"]["episodes_per_level_train"])):
        man = D.build_manifest(cfg, cfg2, names, paths["data_root"], n)
        write_json(man, md / ("train_%s.json" % tag))
        log("manifest %s: %d episodes %s" % (tag, man["n_episodes"], man["group_counts"]))
    for tag, n in (("main", cfg["data"]["eval_episodes_per_level"]), ("smoke", cfg["data"]["smoke"]["eval_episodes_per_level"])):
        rows = S18.eval_rows(cfg, cfg2, names, paths["data_root"], n)
        write_json(rows, md / ("eval_rows_%s.json" % tag))
        log("eval rows %s: %d" % (tag, len(rows)))
    write_json({"swap_cross_level_map": B.mixed_level_map(cfg["data"]["levels"], cfg["eval"]["swap_cross_level"]["seed"])}, md / "swap_maps.json")
    return 0


# ------------------------------------------------------------------------------------------------ caches
def _load_base(cfg, paths, seed, dev):
    from exp002 import model_io as M
    rd = B.base_run_dir(paths, cfg, seed)
    model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, dev)
    return model, tcfg, ep, rd


def run_cache(cfg, cfg2, paths, args):
    return (run_cache_eval if args.kind == "eval" else run_cache_train)(cfg, cfg2, paths, args)


def run_cache_train(cfg, cfg2, paths, args):
    """Frozen-DINOv2 tokens of EVERY raw frame of the train-part episodes (0.9 split, seed 42 of the 900-episode manifest) as fp16, actions, frame-0 mask coverage."""
    import torch
    import hydra
    from exp002 import model_io as M, masks
    from exp002.data import make_dataset_class
    from . import query as Qm
    cd = D.train_cache_dir(paths, args.smoke)
    if (cd / "DONE").exists() and not args.force:
        log("cache %s exists, skip" % cd)
        return 0
    cd.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed0 = args.seed if args.seed is not None else cfg["finetune_seeds"][0]
    model, tcfg, ep, rd = _load_base(cfg, paths, seed0, dev)
    fp = M.encoder_fingerprint(model.encoder)
    man = read_json(manifests_dir(paths) / ("train_%s.json" % ("smoke" if args.smoke else "main")))
    eps = man["episodes"]
    tf = hydra.utils.instantiate(tcfg.env.dataset.transform)
    dims = list(cfg2["data_impl"]["action_dims"])
    ds = make_dataset_class()(eps, transform=tf, normalize_action=False, action_dims=dims)
    # action normalization = the statistics the base model was trained with (all episodes of the 002 run's train_manifest.json, as ManifestDataset); the main manifest must reproduce them
    from exp018 import stages as S18
    a_mean, a_std, _ = S18.action_stats_from_manifest(rd, paths["data_root"], dims)
    m_mean, m_std = D.action_stats([ds.raw_actions[i].numpy() for i in range(len(eps))])
    stat_diff = float(max(np.abs(a_mean.numpy() - m_mean).max(), np.abs(a_std.numpy() - m_std).max()))
    log("action stats: max abs diff base-run manifest vs this manifest %.3e" % stat_diff)
    if not args.smoke:
        assert stat_diff < 1e-4, "the main manifest does not reproduce the base run's action statistics"
    tr_idx, _ = D.split_indices(len(eps), cfg["base"]["split_ratio"], cfg["base"]["val_split_seed"])
    n_obs = np.array([ds.n_obs[i] for i in tr_idx])
    Fmax, N = int(n_obs.max()), len(tr_idx)
    acts_list = [ds.raw_actions[i].numpy() for i in tr_idx]
    actions_raw, n_act = D.raw_action_pad(acts_list)
    log("train cache %s: %d train-part episodes of %d, frames/episode max %d, base seed %d epoch %d, encoder fp %s" % (cd, N, len(eps), Fmax, seed0, ep, fp[:12]))
    tok_path, prog = cd / "tokens.npy", cd / "progress.json"
    start = 0
    if tok_path.exists() and prog.exists() and not args.force:
        tok = np.load(tok_path, mmap_mode="r+")
        start = int(read_json(prog)["next_row"])
        cov0 = np.load(cd / "cov0_partial.npy")
        log("resuming cache at row %d" % start)
    else:
        tok = np.lib.format.open_memmap(tok_path, mode="w+", dtype=np.float16, shape=(N, Fmax, 196, cfg["eval"]["d_visual"]))
        cov0 = np.zeros((N, 196), np.float32)
    t0 = time.time()
    for r in range(start, N):
        i = tr_idx[r]
        obs, _ = ds.get_frames(i, range(int(n_obs[r])))
        x = obs["visual"]
        assert x.shape[-2:] == (224, 224), "frame size %s (mask grid assumes 224)" % (tuple(x.shape),)
        zs = []
        with torch.no_grad():
            for c in range(0, x.shape[0], 32):
                xc = x[c:c + 32].unsqueeze(0).to(dev)
                zs.append(model.encode_obs({"visual": xc, "proprio": torch.zeros(1, xc.shape[1], 1, device=dev)})["visual"][0].cpu())
        z = torch.cat(zs)
        tok[r, :z.shape[0]] = z.numpy().astype(np.float16)
        cov0[r] = Qm.frame0_coverage(M.to_u8(x[:1])[0], masks.cloth_mask, cfg2["mask"])
        if r % 25 == 0:
            tok.flush()
            np.save(cd / "cov0_partial.npy", cov0)
            write_json({"next_row": r + 1}, prog)
            log("cache train %d/%d (%.0f s)" % (r + 1, N, time.time() - t0))
    tok.flush()
    # live check (design doc 2.7): cached fp16 tokens vs a fresh model.encode_obs of single frames
    lc = cfg["cache"]["live_check"]
    rng = np.random.RandomState(0)
    rels = []
    for _ in range(int(lc["n_frames"])):
        r = int(rng.randint(0, N))
        f = int(rng.randint(0, int(n_obs[r])))
        obs, _ = ds.get_frames(tr_idx[r], [f])
        with torch.no_grad():
            live = model.encode_obs({"visual": obs["visual"].unsqueeze(0).to(dev), "proprio": torch.zeros(1, 1, 1, device=dev)})["visual"][0, 0].float().cpu().numpy()
        c = np.asarray(tok[r, f], dtype=np.float32)
        rels.append(float(np.linalg.norm(c - live) / np.linalg.norm(live)))
    log("live check: relative diff max %.3e mean %.3e (tol %.1e)" % (max(rels), float(np.mean(rels)), lc["rel_tol"]))
    if max(rels) >= float(lc["rel_tol"]):
        raise RuntimeError("cache vs live encode_obs relative diff %.3e >= %.1e" % (max(rels), lc["rel_tol"]))
    keep, n_empty = Qm.patch_mask_from_coverage(cov0, cfg["query"]["obj_mask"]["coverage_min"])
    np.save(cd / "n_obs.npy", n_obs)
    np.save(cd / "n_act.npy", n_act)
    np.save(cd / "actions_raw.npy", actions_raw)
    np.save(cd / "cov0.npy", cov0)
    np.savez(cd / "action_stats.npz", mean=a_mean.numpy(), std=a_std.numpy())
    write_json([{"manifest_index": int(i), "name": eps[i]["name"], "group": eps[i]["group"]} for i in tr_idx], cd / "episodes.json")
    write_json({"encoder_fingerprint": fp, "from_run": str(rd), "epoch": ep, "seconds": time.time() - t0, "n_train_episodes": N, "n_manifest_episodes": len(eps), "frames_max": Fmax,
                "dtype": "float16", "live_check_rel_max": max(rels), "live_check_rel": rels, "mask_empty_episodes": n_empty, "mask_coverage_min": cfg["query"]["obj_mask"]["coverage_min"],
                "mask_patches_kept_mean": float(keep.sum(1).mean()), "action_stats_diff_vs_this_manifest": stat_diff}, cd / "meta.json")
    (cd / "DONE").write_text("ok\n")
    return 0


def run_cache_eval(cfg, cfg2, paths, args):
    """Frozen tokens of the 13 macro frames of the test episodes (fp32, uint8-rounded frames as 018), raw actions, frame-0 mask coverage."""
    import torch
    import hydra
    from exp002 import model_io as M, masks
    from exp002.data import make_dataset_class
    from . import query as Qm
    cd = D.eval_cache_dir(paths, args.smoke)
    if (cd / "DONE").exists() and not args.force:
        log("cache %s exists, skip" % cd)
        return 0
    cd.mkdir(parents=True, exist_ok=True)
    rows = read_json(manifests_dir(paths) / ("eval_rows_%s.json" % ("smoke" if args.smoke else "main")))
    E, K = len(rows), cfg["data"]["n_frames"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed0 = args.seed if args.seed is not None else cfg["finetune_seeds"][0]
    model, tcfg, ep, rd = _load_base(cfg, paths, seed0, dev)
    fp = M.encoder_fingerprint(model.encoder)
    tf = hydra.utils.instantiate(tcfg.env.dataset.transform)
    ds = make_dataset_class()(rows, transform=tf, normalize_action=False, action_dims=list(cfg2["data_impl"]["action_dims"]))
    tok = np.lib.format.open_memmap(cd / "tokens.npy", mode="w+", dtype=np.float32, shape=(E, K, 196, cfg["eval"]["d_visual"]))
    acts_raw = np.zeros((E, 60, len(cfg2["data_impl"]["action_dims"])), np.float32)
    cov0 = np.zeros((E, 196), np.float32)
    t0 = time.time()
    bs = int(cfg["eval"]["batch_episodes"])
    for s in range(0, E, bs):
        idx = list(range(s, min(E, s + bs)))
        vis = []
        for i in idx:
            obs, _ = ds.get_frames(i, range(0, 5 * (K - 1) + 1, 5))
            assert ds.n_obs[i] >= 5 * (K - 1) + 1, "%s: only %d frames" % (ds.video_names[i], ds.n_obs[i])
            vis.append(obs["visual"])
            acts_raw[i] = ds.raw_actions[i][:60].numpy()
        v = torch.stack(vis)
        u8 = np.stack([M.to_u8(a) for a in v])
        for j, i in enumerate(idx):
            assert u8.shape[2:4] == (224, 224)
            cov0[i] = Qm.frame0_coverage(u8[j, 0], masks.cloth_mask, cfg2["mask"])
        x = M.frames_to_float(u8).to(dev)
        with torch.no_grad():
            z = model.encode_obs({"visual": x, "proprio": torch.zeros(len(idx), K, 1, device=dev)})["visual"]
        tok[s:s + len(idx)] = z.float().cpu().numpy()
        if (s // bs) % 10 == 0:
            log("cache eval %d/%d (%.0f s)" % (s + len(idx), E, time.time() - t0))
    tok.flush()
    np.save(cd / "actions_raw.npy", acts_raw)
    np.save(cd / "cov0.npy", cov0)
    write_json(rows, cd / "rows.json")
    keep, n_empty = Qm.patch_mask_from_coverage(cov0, cfg["query"]["obj_mask"]["coverage_min"])
    write_json({"encoder_fingerprint": fp, "from_run": str(rd), "epoch": ep, "seconds": time.time() - t0, "E": E, "dtype": "float32", "mask_empty_episodes": n_empty,
                "mask_patches_kept_mean": float(keep.sum(1).mean())}, cd / "meta.json")
    (cd / "DONE").write_text("ok\n")
    return 0


# ------------------------------------------------------------------------------------------------ train
def run_train(cfg, cfg2, paths, args):
    import torch
    from exp002 import model_io as M
    from . import finetune as FT
    from . import query as Qm
    name = B.run_name(args.arm, args.seed, args.smoke)
    rd = B.run_dir(paths, name)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = dict(cfg["train"])
    cache = D.TrainCache(D.train_cache_dir(paths, args.smoke), cfg["base"]["frameskip"], cfg["base"]["num_hist"] + cfg["base"]["num_pred"])
    n = len(cache)
    spe = D.steps_per_epoch(n, t["batch_size"])
    steps = int(cfg["data"]["smoke"]["steps"]) if args.smoke else int(t["steps"])
    if args.smoke:
        t["ckpt_every"] = min(int(t["ckpt_every"]), 25)
        t["log_every"] = 10
    bud = {"n_train_slices": int(n), "steps_per_epoch": spe, "steps": steps, "epochs_equiv": steps / spe}
    if not args.smoke:
        assert spe == t["steps_per_epoch_expected"] and steps == 3 * spe, "step budget differs from 002 (b): %s" % bud
    # same slice count as the branch loader (needs decord only through the dataset class import)
    try:
        from exp002 import data as D2
        import sys
        if str(paths["acwm_src"]) not in sys.path:
            sys.path.insert(0, str(paths["acwm_src"]))
        ntr, nva = D2.count_train_slices(manifests_dir(paths) / ("train_%s.json" % ("smoke" if args.smoke else "main")), cfg["base"]["num_hist"], cfg["base"]["num_pred"], cfg["base"]["frameskip"],
                                         list(cfg2["data_impl"]["action_dims"]))
        bud["branch_n_train_slices"] = int(ntr)
        assert ntr == n, "train slices differ from the branch loader: cache %d vs branch %d" % (n, ntr)
    except ImportError as e:
        log("WARNING: branch slice count not checked (%r)" % (e,))
    log("train %s budget %s" % (name, bud))
    if args.dry_run:
        return 0
    if (rd / "DONE").exists() and not args.force:
        log("train %s: DONE exists, skip" % name)
        return 0
    model, tcfg, ep, base_rd = _load_base(cfg, paths, args.seed, dev)
    fp = M.encoder_fingerprint(model.encoder)
    assert fp == cache.meta["encoder_fingerprint"], "encoder differs from the token cache"
    pd = model.proprio_dim // model.num_proprio_repeat
    assert pd == cfg["query"]["out_dim_expected"], "proprio embedding dim %d != query out dim" % pd
    query = None if args.arm == "N-ft" else Qm.make_query_module(cfg["query"], t["query_init_seed_base"] + int(args.seed)).to(dev)
    use_mask = args.arm == "Q-obj"
    torch.manual_seed(int(args.seed))                       # dropout / any stochastic op stream of the loop: finetune seed (query init used its own seed above)
    keep_rows = Qm.patch_mask_from_coverage(cache.cov0, cfg["query"]["obj_mask"]["coverage_min"])[0]
    n_empty = Qm.patch_mask_from_coverage(cache.cov0, cfg["query"]["obj_mask"]["coverage_min"])[1]
    bud["frame0_mask_empty_train_episodes"] = n_empty

    def get_batch(step):
        ids = D.batch_slice_ids(step, n, t["batch_size"], spe, args.seed, t["order_seed_base"])
        b = cache.batch(ids)
        b["keep"] = keep_rows[b["rows"]]
        return b
    rd.mkdir(parents=True, exist_ok=True)
    write_json({**bud, "arm": args.arm, "seed": int(args.seed), "status": "started", "base_epoch": ep}, rd / "train_budget.json")
    t0 = time.time()
    recs, last = FT.run_finetune(model, query, get_batch, steps, t, rd / "ckpt_latest.pt", dev, use_mask=use_mask, log_path=rd / "train_log.jsonl",
                                 meta={"arm": args.arm, "seed": int(args.seed), "steps": steps, "config_sha256": B.config_sha256(cfg)}, log=log)
    sec = time.time() - t0
    import torch as _t
    _t.save({"parts": {k: v.state_dict() for k, v in FT.trainable_parts(model).items()}, "query": None if query is None else query.state_dict(), "step": last, "arm": args.arm, "seed": int(args.seed)}, rd / "finetuned.pt")
    write_json({**bud, "arm": args.arm, "seed": int(args.seed), "status": "finished", "base_epoch": ep, "wall_seconds_this_session": sec, "last_step": last, "vram_peak_gb": vram_peak_gb()}, rd / "train_budget.json")
    (rd / "DONE").write_text("ok\n")
    return 0


# ------------------------------------------------------------------------------------------------ evaluate
def load_eval_cache(paths, smoke):
    cd = D.eval_cache_dir(paths, smoke)
    if not (cd / "DONE").exists():
        raise FileNotFoundError("%s/DONE missing - run: python run.py cache --kind eval%s" % (cd, " --smoke" if smoke else ""))
    return {"tokens": np.load(cd / "tokens.npy", mmap_mode="r"), "actions_raw": np.load(cd / "actions_raw.npy"), "cov0": np.load(cd / "cov0.npy"), "rows": read_json(cd / "rows.json"), "meta": read_json(cd / "meta.json")}


def evaluate_arm(cfg, cfg2, model, query, arm, cache, acts, train_z_mean, dev, tag=""):
    """Everything for one fine-tuned model. Returns (summary dict, per-episode arrays dict)."""
    from . import evalcore as EC
    from . import query as Qm
    rows = cache["rows"]
    lv = [r["level"] for r in rows]
    rk = [r["rank_in_level"] for r in rows]
    levels, strata = cfg["data"]["levels"], cfg["data"]["strata"]
    tok = cache["tokens"]
    summ, arrs = {"modes": {}}, {}
    keep = None
    if arm == "Q-obj":
        keep, n_empty = Qm.patch_mask_from_coverage(cache["cov0"], cfg["query"]["obj_mask"]["coverage_min"])
        summ["eval_mask_empty_episodes"] = n_empty
    zp = EC.compute_z_phys(query, tok[:, 0], keep, device=dev) if query is not None else None
    mm = B.mixed_level_map(levels, cfg["eval"]["swap_cross_level"]["seed"])
    cross = EC.swap_index_cross(lv, rk, levels, mm)
    within = EC.swap_index_within(lv, rk, cfg["eval"]["swap_within_level"]["shift"])
    t0 = time.time()
    for mode in cfg["eval"]["modes_" + arm]:
        zm = None if zp is None else EC.mode_z(zp, mode, cross, within, train_z_mean)
        Ek = EC.evaluate_mode(model, query, tok, acts, zm, batch=int(cfg["eval"]["batch_episodes"]), horizon=cfg["eval"]["horizon"], device=dev)
        summ["modes"][mode] = EC.summarize_ek(Ek, lv, levels, strata)
        arrs["%s__Ek" % mode] = Ek
        log("%s mode %s: E12_9 %.5f E1_9 %.5f" % (tag, mode, summ["modes"][mode]["E12_9"], summ["modes"][mode]["E1_9"]))
    # descriptive readouts (leave-one-level-out ridge of log nominal area ratio)
    y = np.array([np.log(cfg2["data_impl"]["area_ratio"][l]) for l in lv])
    a = float(cfg["eval"]["readout"]["ridge_alpha"])
    summ["readout"] = {"frame0_mean_patch_token": EC.lolo_readout(np.asarray(tok[:, 0]).mean(1), y, lv, levels, a)}
    if zp is not None:
        summ["readout"]["z_phys"] = EC.lolo_readout(zp, y, lv, levels, a)
        arrs["z_phys"] = zp
        summ["z_phys_std_over_episodes"] = [float(x) for x in zp.std(0)]
    summ["eval_seconds"] = time.time() - t0
    return summ, arrs


def run_evaluate(cfg, cfg2, paths, args):
    import torch
    from exp002 import model_io as M
    from exp018 import stages as S18
    from . import evalcore as EC
    from . import finetune as FT
    from . import query as Qm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = B.run_name(args.arm, args.seed, args.smoke)
    rd = B.run_dir(paths, name)
    if not (rd / "DONE").exists():
        raise FileNotFoundError("%s/DONE missing - train first" % rd)
    cache = load_eval_cache(paths, args.smoke)
    model, tcfg, ep, base_rd = _load_base(cfg, paths, args.seed, dev)
    fp = M.encoder_fingerprint(model.encoder)
    assert fp == cache["meta"]["encoder_fingerprint"], "encoder differs from the eval token cache"
    ft = torch.load(rd / "finetuned.pt", map_location=dev, weights_only=False)
    for k, v in FT.trainable_parts(model).items():
        v.load_state_dict(ft["parts"][k])
    model.eval()
    query = None
    if args.arm != "N-ft":
        query = Qm.make_query_module(cfg["query"], cfg["train"]["query_init_seed_base"] + int(args.seed)).to(dev)
        query.load_state_dict(ft["query"])
        query.eval()
    mean, std, n_tr = S18.action_stats_from_manifest(base_rd, paths["data_root"], cfg2["data_impl"]["action_dims"])
    acts = M.acts_from_raw(torch.as_tensor(cache["actions_raw"]), mean, std).numpy()
    train_z_mean = None
    if query is not None:
        tc = D.TrainCache(D.train_cache_dir(paths, args.smoke), cfg["base"]["frameskip"], cfg["base"]["num_hist"] + cfg["base"]["num_pred"])
        keep = Qm.patch_mask_from_coverage(tc.cov0, cfg["query"]["obj_mask"]["coverage_min"])[0] if args.arm == "Q-obj" else None
        train_z_mean = EC.compute_z_phys(query, tc.tokens[:, 0], keep, device=dev).mean(0)
    summ, arrs = evaluate_arm(cfg, cfg2, model, query, args.arm, cache, acts, train_z_mean, dev, tag=name)
    summ.update({"run": name, "arm": args.arm, "seed": int(args.seed), "base_epoch": int(ep), "smoke": bool(args.smoke), "n_eval_episodes": len(cache["rows"]),
                 "n_train_episodes_for_action_stats": n_tr, "encoder_fingerprint": fp, "finetuned_step": int(ft["step"]), "vram_peak_gb": vram_peak_gb()})
    out = paths["results_dir"] / ("eval_smoke" if args.smoke else "eval")
    write_json(summ, out / (name + ".json"))
    np.savez_compressed(out / (name + ".npz"), **arrs)
    return 0


# ------------------------------------------------------------------------------------------------ aggregate
def run_aggregate(cfg, cfg2, paths, args):
    from . import verdict as V
    d = paths["results_dir"] / ("eval_smoke" if args.smoke else "eval")
    Ek, detail, missing = {a: {} for a in cfg["arms"]}, {}, []
    for arm in cfg["arms"]:
        for s in cfg["finetune_seeds"]:
            nm = B.run_name(arm, s, args.smoke)
            if not (d / (nm + ".json")).exists() or not (d / (nm + ".npz")).exists():
                missing.append("%s_s%d" % (arm, s))
                continue
            r = read_json(d / (nm + ".json"))
            z = np.load(d / (nm + ".npz"))
            Ek[arm][s] = {m: z["%s__Ek" % m] for m in r["modes"]}
            detail["%s_s%d" % (arm, s)] = {k: r[k] for k in r if k not in ("run",)}
    rows = read_json(manifests_dir(paths) / ("eval_rows_%s.json" % ("smoke" if args.smoke else "main")))
    v = V.verdict({a: Ek[a] for a in Ek}, [x["level"] for x in rows], cfg["data"]["levels"], cfg["criteria"], seeds=list(cfg["finetune_seeds"]))
    out = {"experiment": cfg["name"], "pilot": cfg["pilot"], "approved": cfg["approved"], "smoke": bool(args.smoke), "config_sha256": B.config_sha256(cfg), "code_version": B.code_version(),
           "verdict": v, "per_run": detail, "missing_runs": missing, "pilot_reasons": (["config.yaml pilot flag is true"] if cfg["pilot"] else []), "interpretation": None}
    name = "results_smoke.json" if args.smoke else "results.json"
    write_json(out, paths["results_dir"] / name)
    write_json(out, paths["exp"] / name)
    log("aggregate: verdict status %s, missing runs %s" % (v["status"], missing))
    return 0


def dispatch(stage, cfg, cfg2, paths, args):
    fn = {"check": run_check, "manifest": run_manifest, "cache": run_cache, "train": run_train, "evaluate": run_evaluate, "aggregate": run_aggregate}[stage]
    return fn(cfg, cfg2, paths, args)
