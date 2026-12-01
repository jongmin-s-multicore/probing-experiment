#!/usr/bin/env python
"""Experiment 023 entry point (frame-0 learned-query conditioning, matched fine-tune of the 002 (b) checkpoints).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check     : config consistency, branch-code assumptions. Exit 1 if something fails.
  manifest  : training manifests (main 300/level, smoke 16/level), evaluation rows (900 / smoke 27), cross-level swap map
  cache     : (GPU) --kind train|eval [--smoke]: frozen-DINOv2 token caches (train: fp16, every raw frame of the train-part episodes; eval: fp32 13 macro frames) + frame-0 mask coverage
  train     : (GPU) --arm N-ft|Q|Q-obj --seed S [--smoke]: matched fine-tune (5,571 steps; smoke 50 steps), checkpoints every 500 steps with resume
  evaluate  : (GPU) --arm --seed [--smoke]: E1..E12 per episode (modes: main, swap_*, fixed_train_mean) + readouts -> results/eval/<run>.json/.npz
  aggregate : (CPU) collects results/eval, applies the verdict (H023-a/b/c/e1) -> results/results.json (+ ./results.json); interpretation null
  selftest  : CPU unit/integration checks with toy data (design doc section 5 (a)-(f), refusal without approval)
Real-data GPU stages (cache, train, evaluate) are REFUSED (exit 4, no attempt consumed) unless config approved.gpu_smoke (with --smoke) / approved.gpu_main is true.
Exit codes: 0 ok, 1 failure (counts as an attempt, max 3 per stage key, results/attempts.json), 3 config value null, 4 PREFLIGHT failure / refusal (no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp023 import base as B  # noqa: E402
from exp023.base import log, set_seed, ConfigNull  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "manifest", "cache", "train", "evaluate", "aggregate", "selftest"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arm", default=None, choices=[None] + B.ARMS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--kind", default="train", choices=["train", "eval"], help="cache: which token cache")
    ap.add_argument("--smoke", action="store_true", help="smoke scale (16 episodes/level, 50 steps, 3 test episodes/level); outputs are tagged smoke")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    if args.results_dir:
        paths["results_dir"] = Path(args.results_dir).resolve()
    set_seed(cfg["seed"])
    tag = "_".join(x for x in (args.arm, ("s%d" % args.seed) if args.seed is not None else None, args.kind if args.stage == "cache" else None, "smoke" if args.smoke else None) if x)
    start_file_log(paths, args.stage + ("_dry" if args.dry_run else ""), tag)
    log("stage=%s dry_run=%s python=%s conda_env=%s pilot=%s approved=%s results_dir=%s" % (args.stage, args.dry_run, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], cfg["approved"], paths["results_dir"]))
    if args.stage != "selftest":
        warn_conda()
    if args.stage in ("train", "evaluate") and (args.arm is None or args.seed is None):
        ap.error("%s needs --arm and --seed" % args.stage)
    from exp023 import stages as S
    key = "stage:" + args.stage + (":%s_s%s" % (args.arm, args.seed) if args.arm else "") + (":%s" % args.kind if args.stage == "cache" else "") + (":smoke" if args.smoke else "")
    guard = args.stage not in ("check", "selftest") and not args.dry_run
    bad = [] if args.stage in ("selftest", "check", "aggregate") else S.preflight(cfg, cfg2, paths, args)
    if bad:
        msg = "PREFLIGHT ERROR (no attempt consumed): %d problems. First: %s" % (len(bad), "; ".join(bad[:5]))
        log(msg)
        print(msg, file=sys.stderr)
        sys.exit(B.EXIT_PREFLIGHT)
    try:
        if guard:
            S.attempts_check(cfg, paths, key)
        if args.stage == "selftest":
            from exp023 import selftest
            rc = selftest.run(cfg, cfg2)
        else:
            rc = S.dispatch(args.stage, cfg, cfg2, paths, args)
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
