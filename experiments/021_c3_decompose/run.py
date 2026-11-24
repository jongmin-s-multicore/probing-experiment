#!/usr/bin/env python
"""Experiment 021 entry point (decomposition of the 020 C3 failure into background-error (B) and cloth-neighbourhood-error (C) components).   python run.py <stage> [options]
Stages (CPU unless marked GPU):
  check         : config consistency incl. equality with the 020 config, branch-code facts, cache assertions when present
  selftest      : CPU synthetic known-answer tests (log in logs/)
  mkref         : (CPU, local) data/ref020_c3.json from 020 results.json (read only) for the reproduction check   [--res020 PATH] [--cov020 PATH]
  mkmini_local  : (CPU) smoke mini cache from mounted files (020 code)   --out DIR --remote DIR
  prep          : (CPU, needs cv2) 020 prep (coverage of real masks, readout parameters) into $EXP021_CACHE/<main|smoke>/   [--smoke]
  extract       : (GPU) per model: ind rollout errors -> 020 C3 items/donors -> arms read by RD, RP_all9, RP_ind, RK -> results/<main|smoke>/extract/   [--smoke] [--runs cond:seed,...] [--force]
  analyze       : (CPU) cells table, bootstrap CI, error split table, reproduction check, mechanical verdict -> ./results.json (smoke: ./results_smoke.json)   [--smoke]
Exit codes: 0 ok, 1 failure (an attempt, max 3 per stage key in results/attempts.json), 4 PREFLIGHT failure (no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp021 import base as B  # noqa: E402
from exp021.base import log, set_seed  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "selftest", "mkref", "mkmini_local", "prep", "extract", "analyze"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="smoke scale: mini cache, 2 items, 1 model; outputs go to results/smoke")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--remote", default=None)
    ap.add_argument("--res020", default=None)
    ap.add_argument("--cov020", default=None)
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg)
    set_seed(cfg["seed"])
    start_file_log(paths, args.stage + ("_smoke" if args.smoke else ""))
    log("stage=%s python=%s conda_env=%s pilot=%s approved=%s smoke=%s" % (args.stage, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], cfg["approved"], args.smoke))
    if args.stage not in ("selftest", "mkref", "mkmini_local"):
        warn_conda()
    if args.stage in ("mkmini_local",) and not (args.out and args.remote):
        ap.error("mkmini_local needs --out and --remote")
    from exp021 import stages as S
    key = "stage:" + args.stage + (":smoke" if args.smoke else "")
    guard = args.stage not in ("check", "selftest", "mkref", "mkmini_local")
    bad = S.preflight(cfg, cfg2, paths, args)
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
            from exp021 import selftest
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
