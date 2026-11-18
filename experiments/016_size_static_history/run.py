#!/usr/bin/env python
"""Experiment 016 entry point (size: static cue beyond mask features, S1; frame-history identifiability, S2).   python run.py <stage> [options]
Stages: check | export_meta | stage0 | extract | analyze_s1 | analyze_s2 | aggregate | selftest      (every stage except selftest supports --dry-run)
check      : config consistency, cache shapes / dtypes / finiteness, row layout vs 010, meta bundle, seeds available.
export_meta: (CPU; Colab, needs the 002 Q1 cache) mask_feat / actions_raw / pixel16 / rows.json -> $EXP016_CACHE/meta/.
stage0     : (CPU) mask-feature-only R2 table; opens NO representation; freezes windows / thresholds / protocols (lock hash) -> results/stage0.json.
extract    : (GPU, small; approval flag in the notebook) pred_out6 of the (b) checkpoints of train seeds 1, 2 (+ random-init predictors 1234 + seed), pooled files.
analyze_s1 : (CPU) H016-S1 numbers -> results/s1.json.  analyze_s2: (CPU) H016-S2 numbers -> results/s2.json.
aggregate  : (CPU) verdicts S1 / S2 from the numbers and the config thresholds -> results/results.json (+ ./results.json); interpretation stays null.
Exit codes: 0 ok, 1 failure (counts as an attempt, max 3 in <results-dir>/attempts.json), 3 config value null, 4 PREFLIGHT failure (inputs / config / stage0 lock; no attempt consumed)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from exp016 import base as B  # noqa: E402
from exp016.base import log, set_seed, ConfigNull  # noqa: E402
from exp002.common import start_file_log, log_exception, attempts_record, warn_conda  # noqa: E402

STAGES = ["check", "export_meta", "stage0", "extract", "analyze_s1", "analyze_s2", "aggregate", "selftest"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results-dir", default=None, help="separate results folder (pilot); results.json is then marked pilot: true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="analyze_s1 / analyze_s2 / aggregate: reduced bootstrap, permutations and alpha grid (config smoke:); outputs s1_smoke.json etc.; marked pilot: true")
    ap.add_argument("--allow-config-change", action="store_true", help="skip the stage0 lock check (recorded in the outputs; marked pilot: true)")
    ap.add_argument("--seeds", default=None, help="extract: comma separated train seeds (default config extract.train_seeds)")
    ap.add_argument("--fresh", action="store_true", help="extract: redo seeds whose extract_s<k>.json exists")
    args = ap.parse_args()
    cfg = B.load_config(args.config)
    cfg2 = B.load_cfg002(cfg)
    paths = B.resolve_paths(cfg, cfg2)
    if args.results_dir:
        paths["results_dir"] = Path(args.results_dir).resolve()
    set_seed(cfg["seed"])
    start_file_log(paths, args.stage + ("_dry" if args.dry_run else "") + ("_smoke" if args.smoke else ""))
    log("stage=%s dry_run=%s smoke=%s python=%s conda_env=%s pilot_config_flag=%s results_dir=%s" % (args.stage, args.dry_run, args.smoke, sys.executable, os.environ.get("CONDA_DEFAULT_ENV"), cfg["pilot"], paths["results_dir"]))
    if args.stage != "selftest":
        warn_conda()
    from exp016 import stages as S
    from exp016 import data as D
    key = "stage:" + args.stage
    guard = args.stage not in ("check", "selftest") and not args.dry_run
    bad = []
    if args.stage in ("stage0", "analyze_s1", "analyze_s2", "aggregate", "extract", "export_meta"):
        bad += ["config: %s (%s)" % (n, d) for n, ok, d in B.consistency_checks(cfg, cfg2) if not ok]
        md = D.meta_dir(paths)
        if args.stage in ("stage0", "analyze_s1", "analyze_s2") and not (md / "mask_feat.npy").exists():
            bad.append("meta/mask_feat.npy missing in %s (run export_meta on Colab, copy the meta folder here)" % md)
        if args.stage in ("analyze_s1", "analyze_s2"):
            bad += S.lock_problems(cfg, paths, args.allow_config_change)
            src = D.rep_sources(cfg, paths)
            for n in ("enc_dino", "enc_rand") + (("pred_b_s0", "pred_rand_s0") if args.stage == "analyze_s1" else ()):
                if not D.rep_available(src[n]):
                    bad.append("representation %s missing (%s)" % (n, src[n]["full"]))
    if bad:
        msg = "PREFLIGHT ERROR (no attempt consumed): %d problems. First: %s" % (len(bad), "; ".join(bad[:5]))
        log(msg)
        if args.dry_run:
            log("DRY-RUN: continuing the dry run although the preflight failed")
        else:
            print(msg, file=sys.stderr)
            sys.exit(B.EXIT_PREFLIGHT)
    try:
        if guard:
            B.attempts_check(cfg, paths, key)
        rc = 0
        if args.stage == "check":
            rc = S.check(cfg, cfg2, paths)
        elif args.stage == "export_meta":
            S.export_meta(cfg, cfg2, paths, dry_run=args.dry_run)
        elif args.stage == "stage0":
            S.stage0(cfg, cfg2, paths, dry_run=args.dry_run, smoke=args.smoke)
        elif args.stage == "extract":
            seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else None
            S.extract(cfg, cfg2, paths, seeds=seeds, dry_run=args.dry_run, fresh=args.fresh)
        elif args.stage == "analyze_s1":
            S.analyze_s1(cfg, cfg2, paths, dry_run=args.dry_run, smoke=args.smoke, allow_config_change=args.allow_config_change)
        elif args.stage == "analyze_s2":
            S.analyze_s2(cfg, cfg2, paths, dry_run=args.dry_run, smoke=args.smoke, allow_config_change=args.allow_config_change)
        elif args.stage == "aggregate":
            S.aggregate(cfg, cfg2, paths, dry_run=args.dry_run, smoke=args.smoke)
        elif args.stage == "selftest":
            from exp016 import selftest
            rc = selftest.run(cfg, cfg2)
        if guard:
            attempts_record(paths, key, rc == 0)
    except ConfigNull as e:
        if args.dry_run:
            log("DRY-RUN: a real run of this stage would STOP here: %s" % e)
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
