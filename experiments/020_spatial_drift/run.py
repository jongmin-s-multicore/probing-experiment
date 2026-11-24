#!/usr/bin/env python
"""Experiment 020 entry point (rollout spatial-drift diagnosis, 002 (a) single_ind and (b) multi_60_ind_160).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check         : config consistency, branch-code facts, cache assertions (when the cache is present). Exit 1 if something fails.
  selftest      : CPU synthetic known-answer tests for every metric / calibration / verdict branch (log in logs/)
  stats         : (CPU, needs ~/cloth_sim metadata) action mean/std of the six checkpoints' training manifests -> data/action_stats.json   --manifests-dir D --data-root R
  mkmini        : (CPU, needs rclone + Drive) smoke mini cache by range reads (no 3.5 GB download) -> <out>/q1_tokens   --out DIR [--remote gdrive:exp002_work/exp002_cache/q1_tokens]
  mkmini_local  : (CPU) same mini cache from mounted files: --out DIR --remote <dir with tokens_dino.npy ... e.g. /content/drive/MyDrive/exp002_work/exp002_cache/q1_tokens>
  prep          : (CPU, needs cv2) patch coverage of the real masks, source-episode fits (prototype, f-map, threshold, kNN banks) -> $EXP020_CACHE/<main|smoke>/   [--smoke]
  extract       : (GPU) readouts of 12-step rollouts (2 proprio modes), teacher forcing, noise baseline, real tokens, calibration C2/C3 -> results/<main|smoke>/extract/   [--smoke] [--runs cond:seed,...] [--force]
  analyze       : (CPU) slopes, bootstrap, validity, regions, mechanical verdicts -> ./results.json (smoke: ./results_smoke.json)   [--smoke]
  smoke_report  : (CPU) cost extrapolation from the smoke extraction -> results/smoke/cost_estimate.json
Exit codes: 0 ok, 1 failure (counts as an attempt, max 3 per stage key, results/attempts.json), 4 PREFLIGHT failure (missing prerequisite, no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp020 import base as B  # noqa: E402
from exp020.base import log, set_seed  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "selftest", "stats", "mkmini", "mkmini_local", "prep", "extract", "analyze", "smoke_report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="smoke scale: mini cache, 4 episodes, 2 models; outputs go to results/smoke")
    ap.add_argument("--runs", default=None, help="extract: comma list cond:seed")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--manifests-dir", default=None)
    ap.add_argument("--data-root", default=os.path.expanduser("~/cloth_sim"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--remote", default="gdrive:exp002_work/exp002_cache/q1_tokens")
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    set_seed(cfg["seed"])
    start_file_log(paths, args.stage + ("_smoke" if args.smoke else ""))
    log("stage=%s python=%s conda_env=%s pilot_config_flag=%s smoke=%s" % (args.stage, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], args.smoke))
    if args.stage not in ("selftest", "stats", "mkmini", "mkmini_local"):
        warn_conda()
    if args.stage == "stats" and not args.manifests_dir:
        ap.error("stats needs --manifests-dir")
    if args.stage in ("mkmini", "mkmini_local") and not args.out:
        ap.error("mkmini needs --out")
    from exp020 import stages as S
    key = "stage:" + args.stage + (":smoke" if args.smoke else "")
    guard = args.stage not in ("check", "selftest")
    bad = [] if args.stage in ("selftest", "check", "stats", "mkmini", "mkmini_local") else S.preflight(cfg, cfg2, paths, args)
    if bad:
        msg = "PREFLIGHT ERROR (no attempt consumed): %d problems. First: %s" % (len(bad), "; ".join(bad[:6]))
        log(msg)
        print(msg, file=sys.stderr)
        sys.exit(B.EXIT_PREFLIGHT)
    if guard:
        try:
            B.attempts_check(cfg, paths, key)
        except RuntimeError as e:
            log("STOP: %s" % e)
            print("STOP: %s" % e, file=sys.stderr)
            sys.exit(1)
    try:
        if args.stage == "selftest":
            from exp020 import selftest
            rc = selftest.run(cfg, cfg2, paths)
        else:
            rc = S.dispatch(args.stage, cfg, cfg2, paths, args)
        if guard:
            attempts_record(paths, key, rc == 0)
    except Exception as e:
        log_exception(e)
        if guard:
            attempts_record(paths, key, False)
        print("\nFAILED. Paste the log file shown at the top (logs/).", file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
