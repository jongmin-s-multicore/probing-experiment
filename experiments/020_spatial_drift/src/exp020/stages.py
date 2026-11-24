"""Stage implementations of experiment 020 (see run.py). torch / cv2 / hydra are imported lazily inside the stages that need them."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json


def run_list(cfg, args):
    if args.runs:
        out = []
        for t in args.runs.split(","):
            c, s = t.split(":")
            assert c in cfg["conditions"] and int(s) in cfg["train_seeds"], "unknown run %s" % t
            out.append((c, int(s)))
        return out
    if args.smoke:
        return [(c, int(s)) for c, s in cfg["smoke"]["runs"]]
    return [(c, int(s)) for c in cfg["conditions"] for s in cfg["train_seeds"]]


# ------------------------------------------------------------------------------------------------ preflight (exit 4, no attempt consumed)
def preflight(cfg, cfg2, paths, args):
    bad = []
    st = args.stage
    td = B.tokens_dir(paths)
    if st in ("prep", "extract", "analyze", "smoke_report"):
        for f in ("tokens_dino.npy", "frames_u8.npy", "mask_feat.npy", "actions_raw.npy", "episodes.json", "meta.json"):
            if not (td / f).exists():
                bad.append("missing %s (EXP002_CACHE=%s; smoke: build the mini cache with `python run.py mkmini`)" % (td / f, paths["cache002"]))
    if st == "prep":
        try:
            import cv2  # noqa: F401
        except ImportError:
            bad.append("cv2 (opencv) is not importable: the coverage of the real masks needs it")
    if st in ("extract", "analyze"):
        cd = B.cache020_dir(paths, args.smoke)
        if not (cd / "DONE").exists():
            bad.append("%s/DONE missing - run: python run.py prep%s" % (cd, " --smoke" if args.smoke else ""))
    if st == "extract":
        try:
            import torch
            if not torch.cuda.is_available():
                bad.append("no CUDA GPU: the branch ViT predictor builds its attention mask with .to('cuda') (models/vit.py:60), so the rollout cannot run on CPU")
        except ImportError:
            bad.append("torch not importable")
        if not (Path(paths["acwm_src"]) / "train.py").exists():
            bad.append("ACWM-Phys checkout not found: %s (set ACWM_PHYS_SRC)" % paths["acwm_src"])
        if not (Path(paths["data"]) / "action_stats.json").exists():
            bad.append("data/action_stats.json missing (python run.py stats --manifests-dir ...)")
        for c, s in run_list(cfg, args):
            rd = B.run_dir(paths, cfg, c, s)
            for f in ("hydra.yaml", "checkpoints/%s.pth" % cfg["models"]["checkpoint"]):
                if not (rd / f).exists():
                    bad.append("missing %s" % (rd / f))
        if not args.smoke and not cfg["approved"]["gpu_main_extract"]:
            bad.append("config approved.gpu_main_extract is false: the main extraction needs a separate human approval (smoke: use --smoke)")
    if st == "analyze":
        if not list((B.out_dir(paths, args.smoke) / "extract").glob("*.npz")):
            bad.append("no extraction files in %s" % (B.out_dir(paths, args.smoke) / "extract"))
    return bad


# ------------------------------------------------------------------------------------------------ check
def code_assumptions(paths):
    """Facts read from the branch source (commit 5a640be)."""
    src = Path(paths["acwm_src"])
    out = {}
    try:
        v = (src / "models" / "vit.py").read_text()
        out["vit_attention_mask_hardcoded_cuda"] = ".to('cuda')" in v
        w = (src / "models" / "visual_world_model.py").read_text()
        out["rollout_replaces_only_actions"] = "z[..., -self.action_dim:] = act_repeated" in w
        out["has_decoder_attribute"] = "self.decoder" in w
        out["decoder_called_as_tuple"] = "self.decoder(" in w
    except OSError as e:
        out["error"] = str(e)
    return out


def run_check(cfg, cfg2, paths, args):
    ok_all = True
    for name, ok, detail in B.config_checks(cfg, cfg2):
        log("%s %s %s" % ("OK  " if ok else "FAIL", name, detail))
        ok_all &= ok
    ca = code_assumptions(paths)
    log("code assumptions (read from %s): %s" % (paths["acwm_src"], json.dumps(ca)))
    ok_all &= ("error" not in ca)
    td = B.tokens_dir(paths)
    if (td / "episodes.json").exists():
        from . import prep as PR
        try:
            log("cache facts: %s" % PR.check_cache(td))
        except Exception as e:
            log("FAIL cache assertions: %r" % (e,))
            ok_all = False
    else:
        log("INFO cache not present locally (%s): cache assertions are run by `prep` on the machine that has it" % td)
    st = Path(paths["data"]) / "action_stats.json"
    log("action_stats.json present: %s" % st.exists())
    return 0 if ok_all else 1


# ------------------------------------------------------------------------------------------------ stages
def run_extract(cfg, cfg2, paths, args):
    import torch
    from . import extract as EX, readouts as RO
    dev = torch.device("cuda")
    ctx = EX.Context(cfg, cfg2, paths, args.smoke)
    log("evaluation episodes: %d (%s)" % (len(ctx.eval_idx), "smoke" if args.smoke else "main"))
    for cond, seed in run_list(cfg, args):
        rn = B.run_name(cfg, cond, seed)
        out_f = B.out_dir(paths, args.smoke) / "extract" / (rn + ".npz")
        if out_f.exists() and not args.force:
            log("%s exists, skip (use --force)" % out_f)
            continue
        t0 = time.time()
        model, tcfg, ep, fp = EX.load_model(cfg, cfg2, paths, cond, seed, dev, ctx)
        t_load = time.time() - t0
        st = EX.load_actions_stats(paths, cfg, cond, seed)
        rp, rk = RO.load_params_npz(ctx.params_path, cfg, dev)
        from exp002.masks import cloth_mask  # noqa: F401  (import check for cv2)
        ro = RO.ReadoutSet(rd=RO.RDReadout(RO.make_decoder_fn(model), RO.make_mask_fn(cfg2["mask"]), cfg["extract"]["decode_batch"]), rp=rp, rk=rk)
        arrs, meta = EX.extract_model(model, ctx, st, ro, cfg, dev, tag=rn)
        extra = {"run": rn, "condition": cond, "seed": int(seed), "epoch_loaded": int(ep), "encoder_fingerprint": fp, "seconds_load_model": t_load, "smoke": bool(args.smoke),
                 "seconds_total": time.time() - t0, "action_stats_n_train_episodes": st["n_train_episodes"], "config_sha256": B.config_sha256(cfg), "torch": torch.__version__,
                 "gpu": torch.cuda.get_device_name(0), "code_version": B.code_version()}
        p = EX.save_extract(paths, cfg, args.smoke, cond, seed, arrs, meta, extra)
        log("%s saved %s (%.1f MB), main loop %.1fs (%.2fs/episode), calibration %.1fs, peak VRAM %s GB" % (
            rn, p, p.stat().st_size / 1e6, meta["seconds_main_loop"], meta["seconds_per_episode_main"], meta["seconds_calibration"], meta.get("peak_vram_gb")))
        del model, ro
        torch.cuda.empty_cache()
    return 0


def run_smoke_report(cfg, cfg2, paths, args):
    """Cost extrapolation from the smoke extraction meta files. Measurements only; unmeasured items are listed."""
    od = B.out_dir(paths, True) / "extract"
    metas = [read_json(p) for p in sorted(od.glob("*.json"))]
    assert metas, "no smoke extraction meta in %s" % od
    full = cfg["smoke"]["full_scale"]
    cc = cfg["calibration"]
    n_items_full = 2 * int(cc["n_cal_episodes"]) * len(cc["ks"])
    rows = []
    tot = 0.0
    for m in metas:
        E = m["E"]
        t = m["timers"]
        n_items = m["calibration"].get("n_items", 0)
        n_err = m["calibration"].get("n_err_episodes", 1)
        cal_err = t.get("cal_errors", 0.0) * (int(cc["n_err_episodes"]) / max(n_err, 1))
        cal_rest = (t.get("cal_build", 0.0) + t.get("cal_readouts", 0.0)) * (n_items_full / max(n_items, 1))
        main = m["seconds_per_episode_main"] * full["episodes_per_model"]
        est = m["seconds_load_model"] + main + cal_err + cal_rest
        rows.append({"run": m["run"], "episodes": E, "seconds_per_episode_main_loop": m["seconds_per_episode_main"], "timers_seconds": t, "seconds_load_model": m["seconds_load_model"],
                     "estimated_full_seconds_for_this_model": est, "estimated_components": {"main_loop": main, "cal_error_rollouts": cal_err, "cal_build_and_readouts": cal_rest},
                     "peak_vram_gb": m.get("peak_vram_gb"), "npz_bytes": m["npz_bytes"], "estimated_full_npz_gb": m["npz_bytes"] / E * full["episodes_per_model"] / 1e9, "gpu": m.get("gpu")})
        tot += est
    per_model = tot / len(rows)
    prep = {}
    pm = B.cache020_dir(paths, True) / "prep_meta.json"
    if pm.exists():
        p = read_json(pm)
        prep = {"seconds_cov_smoke": p["seconds_cov"], "seconds_fit_smoke": p["seconds_fit"], "n_rows_smoke": p["cache_facts"]["n_rows"], "estimated_full_seconds_cov": p["seconds_cov"] * 1800 / max(p["cache_facts"]["n_rows"], 1),
                "note": "fit time scales with source patches (smoke 36 test + 16 ind rows, bank 20000; full 900 + 300 rows, bank 100000 x 2 folds): not extrapolated"}
    out = {"measured_on_smoke_episodes": [r["episodes"] for r in rows], "per_model": rows, "estimated_total_seconds_for_%d_models" % full["models"]: per_model * full["models"],
           "estimated_total_hours_for_%d_models" % full["models"]: per_model * full["models"] / 3600.0, "prep": prep,
           "storage_estimate_gb_all_models": sum(r["estimated_full_npz_gb"] for r in rows) / len(rows) * full["models"],
           "assumptions": ["linear scaling of the main loop in the number of episodes (smoke batch is smaller than extract.batch_episodes, so per-episode time may be over- or under-estimated)",
                           "calibration scales with the item count and the number of ind error episodes", "model loading time included once per model", "the analysis stage (CPU) is not included and was not measured on the full set"],
           "not_measured": ["throughput at batch_episodes=%d" % cfg["extract"]["batch_episodes"], "full-scale RK bank (100000 patches x 2 folds) timing", "GPU memory at the full bank size", "download/upload time"]}
    write_json(out, B.out_dir(paths, True) / "cost_estimate.json")
    log("cost estimate: %s" % json.dumps({k: v for k, v in out.items() if k not in ("per_model",)}, default=str)[:900])
    return 0


def dispatch(stage, cfg, cfg2, paths, args):
    if stage == "check":
        return run_check(cfg, cfg2, paths, args)
    if stage == "stats":
        from . import prep as PR
        PR.run_stats(cfg, cfg2, args.manifests_dir, args.data_root, Path(paths["data"]) / "action_stats.json")
        return 0
    if stage == "mkmini":
        from . import prep as PR
        sel = PR.build_mini(cfg, args.out, PR.rclone_fetch, args.remote, PR.rclone_small)
        log("mini cache with %d rows written to %s/q1_tokens" % (len(sel), args.out))
        return 0
    if stage == "mkmini_local":
        from . import prep as PR
        sel = PR.build_mini_local(cfg, args.out, args.remote)
        log("mini cache with %d rows written to %s/q1_tokens" % (len(sel), args.out))
        return 0
    if stage == "prep":
        from . import prep as PR
        return PR.run_prep(cfg, cfg2, paths, args.smoke)
    if stage == "extract":
        return run_extract(cfg, cfg2, paths, args)
    if stage == "analyze":
        from . import analyze as AN
        return AN.run_analyze(cfg, cfg2, paths, args.smoke)
    if stage == "smoke_report":
        return run_smoke_report(cfg, cfg2, paths, args)
    raise ValueError(stage)
