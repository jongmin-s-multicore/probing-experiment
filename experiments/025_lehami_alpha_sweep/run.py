"""Experiment 025 entry point: alpha sweep on experiment 024's trained LeHami PushT checkpoints.

    source thread0/repro/env.sh
    python experiments/025_lehami_alpha_sweep/run.py --check     # paths, packages, 024 outputs, upload target
    python experiments/025_lehami_alpha_sweep/run.py --smoke     # tiny sizes, 024's smoke outputs -> results_smoke.json
    python experiments/025_lehami_alpha_sweep/run.py             # main run (config approved: true) -> results.json
    python experiments/025_lehami_alpha_sweep/run.py --selftest  # CPU selftest with a stub planner, no thread0

Other arguments (--stages ratio search test, --force, --no_upload) go to lehami.alpha_sweep.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lehami import alpha_sweep  # noqa: E402
from lehami import experiment  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.selftest:
        sys.path.insert(0, str(HERE))
        import selftest
        return selftest.main()
    flags = [flag for flag, on in (("--smoke", args.smoke), ("--check", args.check)) if on]
    config = HERE / "config.yaml"
    code = alpha_sweep.main(["--config", str(config), *flags, *rest])

    cfg, _ = experiment.load_config(config, args.smoke)
    source = Path(cfg["output_dir"]) / "results.json"
    if not args.check and source.is_file():
        shutil.copyfile(source, HERE / ("results_smoke.json" if args.smoke else "results.json"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
