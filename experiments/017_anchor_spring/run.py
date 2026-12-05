#!/usr/bin/env python
"""Experiment 017 entry point (anchor tokens + spring length preservation, DINO-WM).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check     : config consistency, prerequisites (data, 002 Q1 cache, tracks, branch source, checkpoints), assumptions verified from code. Missing prerequisite -> exit 4, no attempt used.
  stage0    : P0 tracker error measurement on a CPU sample (needs the stage-0 environment: av, cv2, torch hub CoTracker) -> results/stage0_p0.json, results/STAGE0.md
  cost      : parameter count and analytic FLOPs added by the anchor module, expected steps/epoch -> results/cost.json
  manifest  : training manifest of condition (b) (episodes listing from local data)
  tracks    : (GPU) CoTracker pseudo ground truth for the 900 training + 900 evaluation episodes -> $EXP017_CACHE/tracks/
  stage1    : (GPU) one-episode forward/backward of every variant, VRAM and step time -> results/stage1.json
  train     : (GPU) --variant V --seed S [--lambda-c --lambda-s] [--pilot]  -> $EXP017_CACHE/runs/<tag>/
  evaluate  : (GPU) rollouts + decoded masks -> $EXP017_CACHE/rollouts/<tag>.npz   (--control random_init for the random-init controls)
  analyze   : (CPU) size_r2.csv, drift.csv, per-model metrics -> results/
  aggregate : (CPU) paired-seed verdicts -> results/results.json (+ ./results.json); interpretation stays null
  selftest  : CPU unit/integration checks with stand-in modules
Exit codes: 0 ok, 1 failure (counts as an attempt, max 3 per stage key in <results-dir>/attempts.json), 3 config value null, 4 PREFLIGHT failure (no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp017 import base as B  # noqa: E402
from exp017.base import log, set_seed, ConfigNull  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "stage0", "cost", "manifest", "tracks", "stage1", "train", "evaluate", "analyze", "aggregate", "selftest"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lambda-c", type=float, default=None)
    ap.add_argument("--lambda-s", type=float, default=None)
    ap.add_argument("--pilot", action="store_true", help="train: short pilot run (config train.pilot_epochs) tagged pilot_")
    ap.add_argument("--control", default=None, choices=[None, "random_init"])
    ap.add_argument("--max-steps", type=int, default=None, help="train/stage1: stop after N optimizer steps (smoke)")
    ap.add_argument("--max-episodes", type=int, default=None, help="tracks/evaluate: first N rows only (smoke)")
    ap.add_argument("--allow-cpu", action="store_true", help="GPU stages: run on CPU (smoke only, marks outputs smoke)")
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    if args.results_dir:
        paths["results_dir"] = Path(args.results_dir).resolve()
    set_seed(cfg["seed"])
    start_file_log(paths, args.stage + ("_dry" if args.dry_run else ""))
    log("stage=%s dry_run=%s python=%s conda_env=%s pilot_config_flag=%s results_dir=%s" % (args.stage, args.dry_run, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], paths["results_dir"]))
    if args.stage != "selftest":
        warn_conda()
    from exp017 import stages as S
    key = "stage:" + args.stage + ((":%s" % args.variant) if args.variant else "")
    guard = args.stage not in ("check", "selftest") and not args.dry_run
    bad = [] if args.stage == "selftest" else S.preflight(cfg, cfg2, paths, args)
    if bad:
        msg = "PREFLIGHT ERROR (no attempt consumed): %d problems. First: %s" % (len(bad), "; ".join(bad[:5]))
        log(msg)
        if args.dry_run or args.stage == "check":
            log("continuing (%s) although the preflight failed" % ("dry run" if args.dry_run else "check reports, exit code 4 at the end"))
        else:
            print(msg, file=sys.stderr)
            sys.exit(B.EXIT_PREFLIGHT)
    try:
        if guard:
            B.attempts_check(cfg, paths, key)
        rc = 0
        if args.stage == "selftest":
            from exp017 import selftest
            rc = selftest.run(cfg, cfg2)
        else:
            rc = S.dispatch(args.stage, cfg, cfg2, paths, args, bad)
        if guard:
            attempts_record(paths, key, rc == 0)
    except ConfigNull as e:
        if args.dry_run:
            log("DRY-RUN: a real run would STOP here: %s" % e)
            sys.exit(0)
        log_exception(e)
        sys.exit(3)
    except Exception as e:
        log_exception(e)
        if guard:
            attempts_record(paths, key, False)
        print("\nFAILED. Paste the log file shown at the top (logs/).", file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
