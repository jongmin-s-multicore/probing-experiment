"""Stage implementations of experiment 018 (see run.py). torch / hydra / decord are imported lazily inside the GPU stages."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json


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
    """Facts read from the branch source (F14, F15): proprio slot is a zero vector of length 1; loss includes proprio dims; rollout feeds back the predicted proprio."""
    src = Path(paths["acwm_src"])
    out = {}
    try:
        d = (src / "datasets" / "acwm_phys_dset.py").read_text()
        out["F14_get_frames_zero_proprio"] = "torch.zeros(len(frames), 1)" in d and "proprio_dim = 1" in d
        v = (src / "models" / "visual_world_model.py").read_text()
        out["F15_z_loss_includes_proprio"] = "z_pred[:, :, :, :-self.action_dim]" in v
        out["F15_z_visual_loss_logged"] = 'loss_components["z_visual_loss"] = z_visual_loss' in v
        out["F15_rollout_replaces_only_actions"] = "z[..., -self.action_dim:] = act_repeated" in v
        t = (src / "train.py").read_text()
        out["train_dataset_via_hydra_call"] = "hydra.utils.call(" in t and "self.cfg.env.dataset" in t
    except OSError as e:
        out["error"] = str(e)
    return out


def preflight(cfg, cfg2, paths, args):
    """Problems that stop a stage without consuming an attempt (exit 4)."""
    bad = []
    st = args.stage
    if st in ("manifest", "cache", "train", "stage0_g", "evaluate", "smoke_checks"):
        if not (Path(paths["data_root"]) / "ind_test" / "metadata.pt").exists() and st in ("manifest", "cache", "train"):
            bad.append("data not found: %s/ind_test/metadata.pt (set EXP018_DATA)" % paths["data_root"])
    if st in ("train", "cache", "evaluate", "stage0_g", "smoke_checks"):
        if not (Path(paths["acwm_src"]) / "train.py").exists():
            bad.append("ACWM-Phys checkout not found: %s (set ACWM_PHYS_SRC)" % paths["acwm_src"])
    if st == "train":
        for f in ("train_smoke.json" if args.smoke else "train_main.json", "cond_%s.json" % args.arm):
            if not (manifests_dir(paths) / f).exists():
                bad.append("missing %s - run: python run.py manifest" % (manifests_dir(paths) / f))
    return bad


def run_check(cfg, cfg2, paths, args):
    ok_all = True
    for name, ok, detail in B.consistency_checks(cfg, cfg2):
        log("%s %s %s" % ("OK  " if ok else "FAIL", name, detail))
        ok_all &= ok
    ca = code_assumptions(paths)
    log("code assumptions (read from %s): %s" % (paths["acwm_src"], json.dumps(ca)))
    ok_all &= all(v is True for k, v in ca.items() if k != "error") and "error" not in ca
    log("resume patch of 002 present: %s" % B.RESUME_PATCH.exists())
    ok_all &= B.RESUME_PATCH.exists()
    return 0 if ok_all else 1


# ------------------------------------------------------------------------------------------------ manifest
def run_manifest(cfg, cfg2, paths, args):
    from exp002 import data as D2
    from . import data as D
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
    for arm in cfg["arms"]:
        write_json(D.cond_file_content(cfg, cfg2, arm), md / ("cond_%s.json" % arm))
    for tag, n in (("main", cfg["data"]["eval_episodes_per_level"]), ("smoke", cfg["data"]["smoke"]["eval_episodes_per_level"])):
        rows = eval_rows(cfg, cfg2, names, paths["data_root"], n)
        write_json(rows, md / ("eval_rows_%s.json" % tag))
        log("eval rows %s: %d" % (tag, len(rows)))
    write_json({"cond_table": B.cond_table(cfg, cfg2), "train_mean_cond": B.train_mean_cond(cfg, cfg2),
                "mixed_map": B.mixed_level_map(cfg["data"]["levels"], cfg["eval"]["mixed"]["seed"])}, md / "cond_table.json")
    return 0


def eval_rows(cfg, cfg2, names, data_root, n_per_level):
    from exp002 import data as D2
    roles = {l: k for k, ls in cfg["data"]["strata"].items() for l in ls}
    rows = []
    for lvl in cfg["data"]["levels"]:
        sp = D2.split_name(cfg2, lvl, "test")
        for i, nm in enumerate(D2.select_first(names[sp], n_per_level)):
            rows.append({"id": len(rows), "level": lvl, "role": roles[lvl], "split": sp, "name": nm, "dir": str(Path(data_root) / sp), "rank_in_level": i})
    return rows


# ------------------------------------------------------------------------------------------------ cache of frozen-encoder tokens of the test episodes
def cache_dir(paths, smoke):
    return Path(paths["cache"]) / ("tokens_smoke" if smoke else "tokens_main")


def run_cache(cfg, cfg2, paths, args):
    import torch
    import hydra
    from exp002 import model_io as M
    from exp002.data import make_dataset_class
    cd = cache_dir(paths, args.smoke)
    if (cd / "DONE").exists() and not args.force:
        log("cache %s exists, skip" % cd)
        return 0
    cd.mkdir(parents=True, exist_ok=True)
    rows = read_json(manifests_dir(paths) / ("eval_rows_%s.json" % ("smoke" if args.smoke else "main")))
    E, K = len(rows), cfg["data"]["n_frames"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.from_run is None:
        raise B.ConfigNull("cache needs --from-run <run folder name> (any trained checkpoint: only its frozen DINOv2 encoder and transform are used)")
    rd = Path(args.from_run) if os.path.isabs(args.from_run) else B.run_dir(paths, args.from_run)
    model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, dev)
    fp = M.encoder_fingerprint(model.encoder)
    log("cache from %s epoch %d, encoder fingerprint %s, episodes %d" % (rd, ep, fp[:12], E))
    tf = hydra.utils.instantiate(tcfg.env.dataset.transform)
    ds = make_dataset_class()(rows, transform=tf, normalize_action=False, action_dims=list(cfg2["data_impl"]["action_dims"]))
    tok = np.lib.format.open_memmap(cd / "tokens.npy", mode="w+", dtype=np.float32, shape=(E, K, 196, cfg["eval"]["d_visual"]))
    acts_raw = np.zeros((E, 60, len(cfg2["data_impl"]["action_dims"])), np.float32)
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
        x = M.frames_to_float(np.stack([M.to_u8(a) for a in v])).to(dev)      # tokens from the uint8-rounded frames (as the 002 Q1 cache)
        with torch.no_grad():
            z = model.encode_obs({"visual": x, "proprio": torch.zeros(len(idx), K, 1, device=dev)})["visual"]
        tok[s:s + len(idx)] = z.float().cpu().numpy()
        if (s // bs) % 10 == 0:
            log("cache %d/%d (%.0f s)" % (s + len(idx), E, time.time() - t0))
    tok.flush()
    np.save(cd / "actions_raw.npy", acts_raw)
    write_json(rows, cd / "rows.json")
    write_json({"encoder_fingerprint": fp, "from_run": str(rd), "epoch": ep, "seconds": time.time() - t0, "E": E, "dtype": "float32"}, cd / "meta.json")
    (cd / "DONE").write_text("ok\n")
    return 0


def load_cache(paths, smoke):
    cd = cache_dir(paths, smoke)
    if not (cd / "DONE").exists():
        raise FileNotFoundError("%s/DONE missing - run: python run.py cache --from-run <run>%s" % (cd, " --smoke" if smoke else ""))
    return {"tokens": np.load(cd / "tokens.npy", mmap_mode="r"), "actions_raw": np.load(cd / "actions_raw.npy"), "rows": read_json(cd / "rows.json"), "meta": read_json(cd / "meta.json")}


def action_stats_from_manifest(rd, data_root, action_dims):
    """mean/std of the raw training actions exactly as ManifestDataset computes them (normalize_action true): std = torch.std (unbiased) + 1e-6.
    Episode directories of the run's train_manifest.json are mapped to this machine's data root by split name."""
    import torch
    man = read_json(Path(rd) / "train_manifest.json")["episodes"]
    cache, acts = {}, []
    for ep in man:
        sp = Path(ep["dir"]).name
        if sp not in cache:
            m = torch.load(Path(data_root) / sp / "metadata.pt", map_location="cpu", weights_only=True)
            cache[sp] = {Path(e["video_path"]).name: e for e in m}
        acts.append(cache[sp][ep["name"]]["actions"][:, list(action_dims)].float())
    allact = torch.cat(acts)
    return allact.mean(0), allact.std(0) + 1e-6, len(man)


# ------------------------------------------------------------------------------------------------ evaluate
def modes_for(cfg, cfg2, rows, arm, kind):
    """{mode: {"cond": array, "reset": bool}} for kind in (model, rand). N: every condition is 0."""
    from . import evalcore as EC
    table = B.cond_table(cfg, cfg2)
    lv = [r["level"] for r in rows]
    mm = B.mixed_level_map(cfg["data"]["levels"], cfg["eval"]["mixed"]["seed"])
    fx = B.train_mean_cond(cfg, cfg2)
    names = cfg["eval"][{("model", "N"): "modes_N", ("model", "O"): "modes_O", ("rand", "N"): "modes_rand_N", ("rand", "O"): "modes_rand_O"}[(kind, arm)]]
    out = {}
    for n in names:
        out[n] = {"cond": EC.episode_conds(lv, table, n, mixed_map=mm, fixed_value=fx, zero=(arm == "N")), "reset": n != "feedback"}
    return out


def evaluate_checkpoint(cfg, cfg2, paths, model, arm, seed, cache, acts, device, with_rand=True, tag=""):
    """Everything for one trained model. Returns (summary dict, per-episode arrays dict)."""
    from . import evalcore as EC
    rows = cache["rows"]
    lv = [r["level"] for r in rows]
    levels, strata = cfg["data"]["levels"], cfg["data"]["strata"]
    table = B.cond_table(cfg, cfg2)
    summ, arrs = {"modes": {}, "rand_init": {}}, {}
    # (a) per-level conditions of the evaluation episodes differ between levels
    if arm == "O":
        mc = modes_for(cfg, cfg2, rows, "O", "model")["main"]["cond"]
        per_level = {l: sorted(set(np.round(mc[np.array(lv) == l], 12).tolist())) for l in levels}
        assert all(len(v) == 1 for v in per_level.values()), per_level
        summ["check_a_level_conds"] = {"per_level": {l: v[0] for l, v in per_level.items()}, "min_gap": B.check_level_conds({l: v[0] for l, v in per_level.items()}, levels)}
    summ["proprio_diagnostics"] = EC.proprio_diagnostics(model, table, levels)
    t0 = time.time()
    modes = modes_for(cfg, cfg2, rows, arm, "model")
    res = EC.evaluate_modes(model, cache["tokens"], acts, modes, batch=int(cfg["eval"]["batch_episodes"]), device=device, progress=lambda a, b: log("%s eval %d/%d" % (tag, a, b)) if a % 160 == 0 else None)
    for n, r in res.items():
        summ["modes"][n] = EC.summarize_mode(r, lv, levels, strata)
        arrs["%s__E12" % n] = r["E12"]
        arrs["%s__Ek" % n] = r["Ek"]
    if with_rand:
        from exp004 import deep as DP
        view = DP.random_init_predictor(model, int(cfg["eval"]["random_init"]["seed_base"]) + int(seed))
        rmodes = modes_for(cfg, cfg2, rows, arm, "rand")
        rres = EC.evaluate_modes(model, cache["tokens"], acts, rmodes, predict=view.predict, batch=int(cfg["eval"]["batch_episodes"]), device=device)
        for n, r in rres.items():
            summ["rand_init"][n] = EC.summarize_mode(r, lv, levels, strata)
            arrs["rand__%s__E12" % n] = r["E12"]
        summ["rand_init_seed"] = int(cfg["eval"]["random_init"]["seed_base"]) + int(seed)
    summ["eval_seconds"] = time.time() - t0
    return summ, arrs


def prepare_eval_inputs(cfg, cfg2, paths, rd, model, tcfg, cache):
    import torch
    from exp002 import model_io as M
    assert bool(tcfg.normalize_action), "normalize_action must be true (as ManifestDataset in training)"
    fp = M.encoder_fingerprint(model.encoder)
    assert fp == cache["meta"]["encoder_fingerprint"], "encoder differs from the token cache (%s vs %s)" % (fp[:12], cache["meta"]["encoder_fingerprint"][:12])
    mean, std, n_tr = action_stats_from_manifest(rd, paths["data_root"], cfg2["data_impl"]["action_dims"])
    acts = M.acts_from_raw(torch.as_tensor(cache["actions_raw"]), mean, std)
    return acts.numpy(), {"n_train_episodes_for_action_stats": n_tr, "encoder_fingerprint": fp}


def run_evaluate(cfg, cfg2, paths, args):
    import torch
    from exp002 import model_io as M
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = B.run_name(args.arm, args.seed, args.smoke)
    rd = B.run_dir(paths, name)
    cache = load_cache(paths, args.smoke)
    model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, dev)
    acts, extra = prepare_eval_inputs(cfg, cfg2, paths, rd, model, tcfg, cache)
    summ, arrs = evaluate_checkpoint(cfg, cfg2, paths, model, args.arm, args.seed, cache, acts, dev, tag=name)
    summ.update({"run": name, "arm": args.arm, "seed": int(args.seed), "epoch": int(ep), "smoke": bool(args.smoke), "n_eval_episodes": len(cache["rows"]), **extra})
    out = paths["results_dir"] / ("eval_smoke" if args.smoke else "eval")
    write_json(summ, out / (name + ".json"))
    np.savez_compressed(out / (name + ".npz"), **arrs)
    log("%s: E12_9 %s" % (name, {n: round(v["E12_9"], 5) for n, v in summ["modes"].items()}))
    return 0


def run_stage0_g(cfg, cfg2, paths, args):
    """(g) inference only: 002 (b) checkpoints (train seeds 0,1,2), same E12 code with condition 0 (their training input), sd across seeds."""
    import torch
    from exp002 import model_io as M
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_cache(paths, args.smoke)
    levels, strata = cfg["data"]["levels"], cfg["data"]["strata"]
    out = {"description": "E12 (equal weight over 9 sizes) of the 002 (b) multi_60_ind_160 checkpoints, condition 0, mode main; inference only", "seeds": {}, "smoke": bool(args.smoke)}
    vals = []
    for s in cfg["stage0"]["g_checkpoints"]["seeds"]:
        rd = B.run002_dir(paths, cfg, s)
        if not (rd / "checkpoints" / "model_latest.pth").exists():
            raise FileNotFoundError("%s/checkpoints/model_latest.pth missing (002 run, DINO_TRAIN=%s)" % (rd, paths["train002"]))
        model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, dev)
        acts, extra = prepare_eval_inputs(cfg, cfg2, paths, rd, model, tcfg, cache)
        summ, arrs = evaluate_checkpoint(cfg, cfg2, paths, model, "N", s, cache, acts, dev, with_rand=False, tag="002_s%d" % s)
        out["seeds"][str(s)] = {"epoch": int(ep), "run_dir": str(rd), "E12_9_main": summ["modes"]["main"]["E12_9"], "E12_by_level_main": summ["modes"]["main"]["E12_by_level"],
                                "E12_by_stratum_main": summ["modes"]["main"]["E12_by_stratum"], "E12_9_feedback": summ["modes"]["feedback"]["E12_9"], **extra}
        vals.append(summ["modes"]["main"]["E12_9"])
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    ddof = int(cfg["stage0"]["sd_ddof"])
    out.update({"E12_9_per_seed": vals, "E12_9_mean": float(np.mean(vals)), "sd_E12_across_seeds": float(np.std(vals, ddof=ddof)), "sd_ddof": ddof,
                "n_seeds": len(vals), "note": "sd_N for criteria.sd_N is pinned by a human from this value; the 018 N arm is retrained with the current code, so this is a stand-in measurement (CHANGES.md)"})
    write_json(out, paths["results_dir"] / ("stage0_g_smoke.json" if args.smoke else "stage0_g.json"))
    log("stage0 g: E12_9 per seed %s sd (ddof %d) %.6f" % (vals, ddof, out["sd_E12_across_seeds"]))
    return 0


# ------------------------------------------------------------------------------------------------ train
def parse_train_timing(rd, stdout_path):
    """Seconds of the tqdm train / valid bars and of the epoch (train.log timestamps) of a (smoke) run."""
    out = {}
    try:
        txt = Path(stdout_path).read_text(errors="replace")
    except OSError:
        txt = ""
    for kind in ("Train", "Valid"):
        m = re.findall(r"Epoch \d+ %s:\s+100%%[^\n]*?\|\s*(\d+)/(\d+)\s*\[([0-9:]+)<" % kind, txt.replace("\r", "\n"))
        if m:
            n, tot, el = m[-1]
            parts = [int(x) for x in el.split(":")]
            sec = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
            out[kind.lower()] = {"iters": int(tot), "elapsed_s": sec, "s_per_iter": sec / max(1, int(tot))}
    try:
        L = [l for l in (Path(rd) / "train.log").read_text().splitlines() if "Training loss" in l or "Loading dataset" in l or "dataloader batch size" in l]
        import datetime as D
        ts = lambda l: D.datetime.strptime(l[1:24], "%Y-%m-%d %H:%M:%S,%f")
        t_load = [ts(l) for l in L if "dataloader batch size" in l]
        t_ep = [ts(l) for l in L if "Training loss" in l]
        if t_load and t_ep:
            out["epoch1_seconds_from_train_log"] = (t_ep[0] - t_load[0]).total_seconds()
    except Exception as e:
        out["train_log_parse_error"] = str(e)
    return out


def build_cmd(cfg, paths, manifest, cond_file, seed, rd, epochs, smoke):
    b = cfg["base"]
    ov = {"training.epochs": int(epochs), "training.save_every_x_epoch": b["save_every_x_epoch"], "env": b["hydra_env"], "frameskip": b["frameskip"], "num_hist": b["num_hist"],
          "training.batch_size": b["batch_size"], "training.predictor_lr": b["predictor_lr"], "training.seed": int(seed)}
    cmd = [sys.executable, "train.py", "--config-name", "train.yaml"] + ["%s=%s" % (k, v) for k, v in ov.items()]
    cmd += ["env.dataset._target_=exp018.data.load_manifest_slice_train_val", "+env.dataset.manifest=%s" % manifest, "+env.dataset.cond_file=%s" % cond_file,
            "ckpt_base_path=%s" % paths["train_base"], "hydra.run.dir=%s" % rd]
    env = dict(os.environ)
    src = str(B.EXP_DIR / "src") + os.pathsep + str(B.EXPS / "002_single_size_sweep" / "src")
    env.update({"DATASET_DIR": str(Path(paths["work"]) / "data"), "WANDB_MODE": env.get("WANDB_MODE", "disabled"), "HYDRA_FULL_ERROR": "1", "PYTHONPATH": src + os.pathsep + env.get("PYTHONPATH", "")})
    return cmd, env


def run_train(cfg, cfg2, paths, args):
    from exp002 import trainrun as T2
    from exp002 import budget as BG
    from exp002 import data as D2
    name = B.run_name(args.arm, args.seed, args.smoke)
    rd = B.run_dir(paths, name)
    md = manifests_dir(paths)
    man = md / ("train_smoke.json" if args.smoke else "train_main.json")
    cond_file = md / ("cond_%s.json" % args.arm)
    epochs = 1 if args.smoke else int(cfg["base"]["epochs"])
    if str(paths["acwm_src"]) not in sys.path:
        sys.path.insert(0, str(paths["acwm_src"]))
    ntr, nva = D2.count_train_slices(man, cfg["base"]["num_hist"], cfg["base"]["num_pred"], cfg["base"]["frameskip"], list(cfg2["data_impl"]["action_dims"]))
    spe = BG.steps_per_epoch(ntr, cfg["base"]["batch_size"], "ceil")
    bud = {"n_train_slices": ntr, "n_valid_slices": nva, "steps_per_epoch": spe, "epochs": epochs, "steps_computed": spe * epochs,
           "steps_note": "computed = epochs x ceil(slices / batch); not read from the optimizer"}
    if not args.smoke:
        assert spe == cfg["base"]["steps_per_epoch_expected"] and spe * epochs == cfg["base"]["steps_total_expected"], "step budget differs from 002 (b): %s" % bud
    cmd, env = build_cmd(cfg, paths, man, cond_file, args.seed, rd, epochs, args.smoke)
    log("train %s cwd=%s budget %s\n  %s" % (name, paths["acwm_src"], bud, " ".join(cmd)))
    if args.dry_run:
        return 0
    if (rd / "DONE").exists() and not args.force:
        log("train %s: DONE exists, skip" % name)
        return 0
    if (rd / "checkpoints" / "model_latest.pth").exists() and not T2.train_py_is_patched(paths["acwm_src"]):
        log("train %s: checkpoint exists but train.py is not the resume-patched file; refusing (apply %s)" % (name, B.RESUME_PATCH))
        return 1
    if not T2.train_py_is_patched(paths["acwm_src"]):
        log("WARNING: %s/train.py is NOT patched with 002 colab/train_resume.patch (needed for resume and for the same val() as the 002 runs)" % paths["acwm_src"])
    rd.mkdir(parents=True, exist_ok=True)
    write_json(read_json(man), rd / "train_manifest.json")
    write_json(read_json(cond_file), rd / "cond_file.json")
    write_json({**bud, "arm": args.arm, "seed": int(args.seed), "status": "started"}, rd / "train_budget.json")
    t0 = time.time()
    stdout_path = rd / "train_stdout.txt"
    rc, tail = T2.stream(cmd, paths["acwm_src"], env, logfile=str(stdout_path))
    sec = time.time() - t0
    timing = {"wall_seconds": sec, **parse_train_timing(rd, stdout_path)}
    write_json({**bud, "arm": args.arm, "seed": int(args.seed), "status": "finished" if rc == 0 else "failed", "returncode": rc, "timing": timing}, rd / "train_budget.json")
    log("train %s rc=%d wall %.1f s timing %s" % (name, rc, sec, timing))
    if rc == 0:
        (rd / "DONE").write_text("ok\n")
    return rc


# ------------------------------------------------------------------------------------------------ smoke checks (GPU, after the 1 epoch smoke runs)
def check_epoch_logs(path):
    """(d): the arm comparison loss z_visual_loss is logged (train and val)."""
    keys = set()
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
                keys |= set(json.loads(line).keys())
    return {"n_records": n, "has_train_z_visual_loss": "train_z_visual_loss" in keys, "has_val_z_visual_loss": "val_z_visual_loss" in keys,
            "z_keys": sorted(k for k in keys if "z_" in k and "loss" in k)}


def run_smoke_checks(cfg, cfg2, paths, args):
    """(a)-(e) on the real branch model of the smoke runs: build_z equals model.encode, set_cond_slot touches only the proprio channels, the loader proprio differs by level (O),
    the epoch log has z_visual_loss, proprio encoder norm / embedding distance log."""
    import torch
    from exp002 import model_io as M
    from . import evalcore as EC
    from . import data as D
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_cache(paths, True)
    levels = cfg["data"]["levels"]
    table = B.cond_table(cfg, cfg2)
    out = {"smoke": True, "runs": {}}
    rows = cache["rows"]
    lv = np.array([r["level"] for r in rows])
    for arm in cfg["stage0"]["smoke_arms"]:
        name = B.run_name(arm, cfg["stage0"]["smoke_seed"], True)
        rd = B.run_dir(paths, name)
        model, tcfg, ep = M.load_world_model(paths["acwm_src"], rd, dev)
        acts, extra = prepare_eval_inputs(cfg, cfg2, paths, rd, model, tcfg, cache)
        r = {"epoch": ep, **extra}
        # build_z vs model.encode (real DINO path) on 2 episodes
        idx = [0, len(rows) - 1]
        tok = torch.as_tensor(np.asarray(cache["tokens"][idx]), dtype=torch.float32, device=dev)
        ac = torch.as_tensor(acts[idx], dtype=torch.float32, device=dev)
        c = torch.as_tensor(np.array([table[lv[i]] if arm == "O" else 0.0 for i in idx]), dtype=torch.float32, device=dev)
        z_b = EC.build_z(model, tok, ac, c[:, None].expand(-1, tok.shape[1]))
        r["build_z_shape"] = list(z_b.shape)
        r["build_z_proprio_dim"], r["build_z_action_dim"] = int(model.proprio_dim), int(model.action_dim)
        r["check_b_slot_bounds"] = EC.slot_bounds(model)
        zz = z_b[:, :1].clone()
        before = zz.clone()
        EC.set_cond_slot(model, zz, torch.full((2,), 0.3, device=dev))
        lo, hi = EC.slot_bounds(model)
        changed = (zz != before).any(0).any(0).any(0)
        r["check_b_only_proprio_channels_changed"] = bool(changed[:lo].sum() == 0 and changed[hi:].sum() == 0 and bool(torch.allclose(zz[..., lo:hi], model.encode_proprio(torch.full((2, 1, 1), 0.3, device=dev))[:, :, None, :].expand(-1, -1, zz.shape[2], -1))))
        r["check_c_visual_dims"] = int(EC.D_VIS)
        r["check_d_epoch_logs"] = check_epoch_logs(rd / "epoch_logs.jsonl") if (rd / "epoch_logs.jsonl").exists() else "epoch_logs.jsonl missing"
        r["check_e_proprio"] = EC.proprio_diagnostics(model, table, levels)
        out["runs"][name] = r
        del model
    # loader check on the O smoke manifest (needs decord)
    man = read_json(manifests_dir(paths) / "train_smoke.json")
    for arm in cfg["stage0"]["smoke_arms"]:
        cond = read_json(manifests_dir(paths) / ("cond_%s.json" % arm))
        ds = D.make_cond_dataset_class()(man["episodes"], cond, transform=None, normalize_action=True, action_dims=list(cfg2["data_impl"]["action_dims"]))
        per = {}
        for i in range(0, len(man["episodes"]), 1):
            g = man["episodes"][i]["group"]
            if g in per:
                continue
            obs, _ = ds.get_frames(i, [0, 5])
            per[g] = obs["proprio"].flatten().tolist()
        out.setdefault("loader_proprio_by_level", {})[arm] = per
    write_json(out, paths["results_dir"] / "smoke_checks.json")
    log("smoke checks written")
    return 0


# ------------------------------------------------------------------------------------------------ aggregate
def run_aggregate(cfg, cfg2, paths, args):
    from . import verdict as V
    d = paths["results_dir"] / ("eval_smoke" if args.smoke else "eval")
    arms = {"N": {}, "O": {}}
    detail = {}
    for arm in cfg["arms"]:
        for s in cfg["train_seeds"]:
            f = d / (B.run_name(arm, s, args.smoke) + ".json")
            if not f.exists():
                continue
            r = read_json(f)
            arms[arm][s] = {n: v["E12_9"] for n, v in r["modes"].items()}
            detail["%s_s%d" % (arm, s)] = {"modes": {n: {k: v[k] for k in ("E12_9", "E12_by_stratum", "E12_by_level", "tf_mse_9", "tf_norm_9")} for n, v in r["modes"].items()},
                                           "rand_init": {n: {k: v[k] for k in ("E12_9", "E12_by_stratum")} for n, v in r.get("rand_init", {}).items()}, "epoch": r["epoch"]}
    crit = dict(cfg["criteria"])
    out = {"experiment": cfg["name"], "pilot": cfg["pilot"], "smoke": bool(args.smoke), "config_sha256": B.config_sha256(cfg), "code_version": B.code_version(),
           "verdict": V.verdict(arms, crit), "per_run": detail, "missing_runs": [("%s_s%d" % (a, s)) for a in cfg["arms"] for s in cfg["train_seeds"] if s not in arms[a]],
           "stage0_g": (read_json(paths["results_dir"] / "stage0_g.json") if (paths["results_dir"] / "stage0_g.json").exists() else None),
           "pilot_reasons": (["config.yaml pilot flag is true"] if cfg["pilot"] else []), "interpretation": None}
    name = "results_smoke.json" if args.smoke else "results.json"
    write_json(out, paths["results_dir"] / name)
    write_json(out, paths["exp"] / name)
    log("aggregate: verdict status %s, missing runs %s" % (out["verdict"]["status"], out["missing_runs"]))
    return 0


def dispatch(stage, cfg, cfg2, paths, args):
    fn = {"check": run_check, "manifest": run_manifest, "cache": run_cache, "train": run_train, "evaluate": run_evaluate, "stage0_g": run_stage0_g,
          "smoke_checks": run_smoke_checks, "aggregate": run_aggregate}[stage]
    return fn(cfg, cfg2, paths, args)
