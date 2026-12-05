"""Stage implementations of 022 (see run.py)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log


def preflight(cfg, cfg2, paths, args):
    """Problems that must stop a stage before any attempt is consumed (list of strings)."""
    bad = []
    if args.stage in ("mkmini", "pool", "extract", "analyze", "figures") and not args.smoke:
        bad += B.flag_problems(cfg)
    fails = [n for n, ok, d in B.config_checks(cfg, cfg2) if not ok]
    bad += ["config check failed: %s" % n for n in fails]
    if args.stage == "extract":
        for p in ("data", "train", "acwm_src"):
            if not Path(paths[p]).exists():
                bad.append("path %s missing: %s" % (p, paths[p]))
    return bad


def run_list(cfg, args):
    if args.runs:
        return [B.run_name(*B.parse_run(s)) for s in args.runs.split(",")]
    if args.smoke:
        return [B.run_name(*B.parse_run(s)) for s in cfg["impl"]["smoke"]["runs"]]
    return B.run_names(cfg)


def prov():
    return {"git_commit_passed_in": os.environ.get("EXP022_GIT_COMMIT") or None, "code_bundle_sha256": os.environ.get("EXP022_CODE_BUNDLE_SHA256") or None}


def stage_check(cfg, cfg2, paths, args):
    for n, ok, d in B.config_checks(cfg, cfg2):
        log("%s: %s %s" % ("OK  " if ok else "FAIL", n, d))
    fl = B.flag_problems(cfg)
    log("main-run refusal reasons (empty = main allowed): %s" % fl)
    for p in ("data", "train", "acwm_src", "action_stats", "ref006"):
        log("path %s = %s exists=%s" % (p, paths[p], Path(paths[p]).exists()))
    return 0 if all(ok for _, ok, _ in B.config_checks(cfg, cfg2)) else 1


def stage_extract(cfg, cfg2, paths, args):
    import torch
    from . import gpu as G
    od = B.out_dir(paths, args.smoke)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        log("WARNING no CUDA: the real predictor cannot be run on CPU in reasonable time (004 README)")
    C = G.load_cache(paths["data"])
    runs = run_list(cfg, args)
    stats = {}
    for run in runs:
        ed = od / "extract" / run
        if (ed / "DONE").exists() and not args.force:
            log("extract %s: DONE exists, skip" % run)
            continue
        for f in ed.glob("*") if ed.exists() else []:
            f.unlink()
        t0 = time.time()
        try:
            meta = G.extract_run(cfg, cfg2, paths, run, dev, C, ed, smoke_stats=stats)
        except B.CheckFailed as e:
            for f in (ed.glob("*") if ed.exists() else []):
                f.unlink()
            B.write_json({"note": "A pre-measurement check failed during extract. Nothing was kept. Diagnostic, not a result.", "run": run, "error": str(e)}, od / "check_failed_extract_%s.json" % run)
            log("CHECK FAILED (nothing written): %s" % e)
            return 3
        log("extract %s finished in %.1fs, peak mem %s GiB" % (run, time.time() - t0, meta.get("peak_cuda_mem_gib")))
    return 0


def stage_pool(cfg, cfg2, paths, args):
    from . import prep as P
    od = B.out_dir(paths, args.smoke) / "data"
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P.pool_tokens(paths["data"], od / "pooled_tokens.npy")
    for f in ("episodes.json", "meta.json"):
        (od / f).write_bytes((Path(paths["data"]) / f).read_bytes())
    log("pool: %.1fs" % (time.time() - t0))
    return 0


def write_results(obj, path):
    obj = B.C2._clean(obj)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(tmp, path)


def stage_analyze(cfg, cfg2, paths, args):
    from . import analysis as A
    t0 = time.time()
    try:
        res = A.analyze(cfg, cfg2, paths, args.smoke, runs=run_list(cfg, args) if args.runs else None)
    except B.CheckFailed as e:
        od = B.out_dir(paths, args.smoke)
        B.write_json({"note": "A pre-measurement check failed. NO results.json was written. This file is a diagnostic, not a result.", "error": str(e)}, od / "check_failed.json")
        log("CHECK FAILED (no results written): %s" % e)
        return 3
    res.update({"experiment": cfg["name"], "hypothesis": cfg["hypothesis"], "mode": "smoke" if args.smoke else "main", "interpretation": None, "verdict": None,
                "config_sha256": B.sha256_file(cfg["_config_path"]), "config002_sha256": cfg2["_config002_sha256"], "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                "provenance": prov(), "environment": B.C2.env_info(), "created": time.strftime("%F %T"),
                "notes": ["proprio input of the world model is a zero placeholder in this data pipeline (006 metadata_fields note), so the real encoded proprio is the same vector for every row and frame",
                          "retrained probes are refitted per cell on the probe-training rows; fixed_ruler is fitted per node on teacher-forced hidden of all 12 steps; transfer is the 006 probe on real encoder tokens (out node only)",
                          "r2c = 1 - MSE(role) / Var(label over all test episodes) (008 common label variance definition)",
                          "descriptive experiment: no thresholds, no verdict, interpretation is null"]})
    target = Path(paths["exp"]) / ("results_smoke.json" if args.smoke else "results.json")
    write_results(res, target)
    log("wrote %s (%.1f MB) in %.0fs" % (target, target.stat().st_size / 1e6, time.time() - t0))
    return 0


def stage_figures(cfg, cfg2, paths, args):
    from . import figures as F
    target = Path(paths["exp"]) / ("results_smoke.json" if args.smoke else "results.json")
    with open(target, encoding="utf-8") as fh:
        res = json.load(fh)
    od = B.out_dir(paths, args.smoke)
    frames = {run: od / "extract" / run / "spatial.npz" for run in (res.get("spatial_maps") or {})}
    out = Path(paths["exp"]) / "analysis" / ("smoke" if args.smoke else "main")
    files = F.build(res, out, frames)
    log("figures: %s" % files)
    return 0


def dispatch(stage, cfg, cfg2, paths, args):
    if stage == "check":
        return stage_check(cfg, cfg2, paths, args)
    if stage == "mkmini":
        from . import prep as P
        sel = P.build_mini(cfg, args.out, args.remote)
        log("mini cache with %d rows -> %s" % (len(sel), args.out))
        return 0
    if stage == "mkmini_rclone":
        from . import prep as P
        sel = P.build_mini_rclone(cfg, args.out, args.remote)
        log("mini cache (rclone) with %d rows -> %s" % (len(sel), args.out))
        return 0
    if stage == "pool":
        return stage_pool(cfg, cfg2, paths, args)
    if stage == "extract":
        return stage_extract(cfg, cfg2, paths, args)
    if stage == "analyze":
        return stage_analyze(cfg, cfg2, paths, args)
    if stage == "figures":
        return stage_figures(cfg, cfg2, paths, args)
    raise ValueError(stage)
