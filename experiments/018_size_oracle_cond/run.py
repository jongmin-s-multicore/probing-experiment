#!/usr/bin/env python
"""Experiment 018 entry point (size oracle conditioning: arm N vs arm O, DINO-WM).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check        : config consistency, branch-code assumptions (F14/F15), resume patch present. Exit 1 if something fails.
  manifest     : training manifests (main 300/level, smoke 16/level), condition files (N: 0, O: c), evaluation rows (900 / smoke 27), condition table
  cache        : (GPU) frozen-DINOv2 visual tokens of the test episodes + raw actions -> $EXP018_CACHE/tokens_{main,smoke}/   (--from-run <run>, --smoke)
  train        : (GPU) --arm N|O --seed S [--smoke] one run with the unmodified branch train.py (resume patch of 002); smoke = 1 epoch, 16 episodes/level
  evaluate     : (GPU) --arm --seed [--smoke]  E12 and controls of one trained run -> results/eval/<run>.json (+ .npz per-episode)
  stage0_g     : (GPU) E12 of the three 002 (b) checkpoints (inference only) -> results/stage0_g.json (sd_E12_across_seeds)
  smoke_checks : (GPU) 0-stage checks (a)-(e) on the real smoke runs -> results/smoke_checks.json
  aggregate    : (CPU) collects results/eval/*.json, applies the verdict function of hypotheses.md 018 -> results/results.json (+ ./results.json); interpretation null
  selftest     : CPU unit/integration checks with toy data
Exit codes: 0 ok, 1 failure (counts as an attempt, max 3 per stage key, results/attempts.json), 3 config value null, 4 PREFLIGHT failure (no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp018 import base as B  # noqa: E402
from exp018.base import log, set_seed, ConfigNull  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "manifest", "cache", "train", "evaluate", "stage0_g", "smoke_checks", "aggregate", "selftest"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arm", default=None, choices=[None, "N", "O"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="smoke scale (1 epoch, 16 episodes/level, 3 test episodes/level); outputs are tagged smoke")
    ap.add_argument("--from-run", default=None, help="cache: run folder name or absolute path whose frozen encoder is used")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    if args.results_dir:
        paths["results_dir"] = Path(args.results_dir).resolve()
    set_seed(cfg["seed"])
    tag = "_".join(x for x in (args.arm, ("s%d" % args.seed) if args.seed is not None else None, "smoke" if args.smoke else None) if x)
    start_file_log(paths, args.stage + ("_dry" if args.dry_run else ""), tag)
    log("stage=%s dry_run=%s python=%s conda_env=%s pilot_config_flag=%s results_dir=%s" % (args.stage, args.dry_run, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], paths["results_dir"]))
    if args.stage != "selftest":
        warn_conda()
    if args.stage == "train" and (args.arm is None or args.seed is None):
        ap.error("train needs --arm and --seed")
    if args.stage == "evaluate" and (args.arm is None or args.seed is None):
        ap.error("evaluate needs --arm and --seed")
    from exp018 import stages as S
    key = "stage:" + args.stage + (":%s_s%s" % (args.arm, args.seed) if args.arm else "") + (":smoke" if args.smoke else "")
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
            from exp018 import selftest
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
