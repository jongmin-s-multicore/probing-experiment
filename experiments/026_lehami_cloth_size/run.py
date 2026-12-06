"""Experiment 026 entry point: LeHami vs DINO-WM size read-out along an open-loop rollout on cloth-sim (mid4).

    source thread0/repro/env.sh        # plus DINOWM_SRC, see pod_026.sh
    python experiments/026_lehami_cloth_size/run.py --check     # paths, packages, frame cache, checkpoints, upload target
    python experiments/026_lehami_cloth_size/run.py --smoke     # every stage at a tiny size -> results_smoke.json
    python experiments/026_lehami_cloth_size/run.py             # main run (config approved: true) -> results.json
    python experiments/026_lehami_cloth_size/run.py --selftest  # CPU selftest, no GPU, no real data
    CUDA_VISIBLE_DEVICES=<g> python experiments/026_lehami_cloth_size/run.py --unit <seed> train   # one unit in this process (per-seed GPU parallelism)

Other arguments (--stages, --force, --no_upload) go to lehami.cloth_experiment.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lehami import cloth_experiment  # noqa: E402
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
    code = cloth_experiment.main(["--config", str(config), *flags, *rest])

    cfg, _ = experiment.load_config(config, args.smoke)
    source = Path(cfg["output_dir"]) / "results.json"
    if not args.check and "--unit" not in rest and source.is_file():
        shutil.copyfile(source, HERE / ("results_smoke.json" if args.smoke else "results.json"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
