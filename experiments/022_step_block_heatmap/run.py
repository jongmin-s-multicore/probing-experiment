#!/usr/bin/env python
"""Experiment 022 (step x predictor-block size readout heatmap; descriptive, no verdict).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check      config consistency, main-run refusal reasons, paths
  selftest   CPU synthetic tests incl. failure cases of the four checks (log in logs/)
  mkmini     (CPU) smoke mini cache from the mounted 002 cache   --out DIR --remote DIR
  mkmini_rclone (CPU) same through the local rclone remote (range reads, read only)   --out DIR --remote gdrive:exp002_work/exp002_cache/q1_tokens
  pool       (CPU) patch means of the cached encoder tokens -> results/<main|smoke>/data   [--smoke]
  extract    (GPU) per model: 3 modes x 12 steps x 8 nodes pooled latents + checks 1-3 + patch latents of the map episodes -> results/<main|smoke>/extract/<run>/   [--smoke] [--runs cond:seed,...] [--force]
  analyze    (CPU) probes, differences, seed summaries, check 3/4, spatial maps -> ./results.json (smoke: ./results_smoke.json). A failed check writes NO results (exit 3)   [--smoke]
  figures    (CPU, matplotlib) analysis/<main|smoke>/*.png and plotted_values_022.json from results.json only   [--smoke]
Exit codes: 0 ok, 1 failure (an attempt, max 3 per stage key in results/attempts.json), 3 a check failed (no results written), 4 preflight failure (no attempt consumed).
The main run (no --smoke) is refused unless config has pilot: false and approved.gpu_main: true."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp022 import base as B  # noqa: E402
from exp022.base import log, set_seed  # noqa: E402
from exp002.common import start_file_log, log_exception, warn_conda  # noqa: E402

STAGES = ["check", "selftest", "mkmini", "mkmini_rclone", "pool", "extract", "analyze", "figures"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--remote", default=None)
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    set_seed(cfg["seed"])
    start_file_log(paths, args.stage + ("_smoke" if args.smoke else ""))
    log("stage=%s python=%s conda_env=%s pilot=%s approved=%s smoke=%s" % (args.stage, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], cfg["approved"], args.smoke))
    if args.stage in ("mkmini", "mkmini_rclone") and not (args.out and args.remote):
        ap.error("mkmini needs --out and --remote")
    from exp022 import stages as S
    key = "stage:" + args.stage + (":smoke" if args.smoke else "")
    guard = args.stage not in ("check", "selftest", "mkmini", "mkmini_rclone")
    if args.stage != "selftest":
        bad = S.preflight(cfg, cfg2, paths, args)
        if bad:
            msg = "PREFLIGHT ERROR (no attempt consumed): %d problems. First: %s" % (len(bad), "; ".join(bad[:6]))
            log(msg)
            print(msg, file=sys.stderr)
            sys.exit(4)
    if guard:
        try:
            B.attempts_check(cfg, paths, key)
        except RuntimeError as e:
            log("STOP: %s" % e)
            sys.exit(1)
    try:
        if args.stage == "selftest":
            from exp022 import selftest
            rc = selftest.run(cfg, cfg2, paths)
        else:
            rc = S.dispatch(args.stage, cfg, cfg2, paths, args)
        if guard:
            B.attempts_record(paths, key, rc in (0, 3))          # a failed check is not a code failure; it is reported
    except Exception as e:
        log_exception(e)
        if guard:
            B.attempts_record(paths, key, False)
        print("\nFAILED. See the log file shown at the top (logs/).", file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
