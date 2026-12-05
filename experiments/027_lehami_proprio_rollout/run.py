"""Experiment 027 entry point: LeHami with proprio and a rollout loss over the evaluated horizon, on PushT and cloth-move.

    source thread0/repro/env.sh
    python experiments/027_lehami_proprio_rollout/run.py --selftest                    # CPU selftest, no thread0, no real data
    python experiments/027_lehami_proprio_rollout/run.py --check                       # paths, packages, reference results, caches, upload target
    python experiments/027_lehami_proprio_rollout/run.py --smoke                       # every stage at a tiny size -> results_smoke.json
    python experiments/027_lehami_proprio_rollout/run.py                               # main run (config approved: true) -> results.json
    python experiments/027_lehami_proprio_rollout/run.py --benchmark pusht             # one section of the config's 'benchmarks'
    python experiments/027_lehami_proprio_rollout/run.py --benchmark pusht_noproprio   # an ablation section (runs only when named)

Without --benchmark the sections of the config's ``run_order`` run, one after the other. A section's ``runner`` picks
the runner: ``planning`` -> lehami.experiment, ``cloth`` -> lehami.cloth_experiment. Other arguments (--stages, --force,
--no_upload; --datasets for a planning section) go to the runner of every selected section.

At the end ``results.json`` (``results_smoke.json`` with --smoke) of this folder is written:
``{"name", "benchmarks": {section: the results.json of that section's output directory}}`` for every section of the
config that has one, whether it ran now or earlier. Nothing is written with --check or when no section has a
results.json. The exit code is the largest exit code of the sections that ran.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lehami import cloth_experiment  # noqa: E402
from lehami import experiment  # noqa: E402

RUNNERS = {"planning": experiment.main, "cloth": cloth_experiment.main}


def run_section(runner, argv) -> int:
    """The runner's exit code. A SystemExit of the runner (an argument it refuses) is that section's exit code, so
    the other sections still run."""
    try:
        return int(runner(argv))
    except SystemExit as error:
        if error.code is None or isinstance(error.code, int):
            return int(error.code or 0)
        print(error.code, file=sys.stderr)
        return 1


def merged_results(config: Path, smoke: bool) -> dict:
    """``{"name", "benchmarks": {section: results.json of its output directory}}`` for the sections that have one."""
    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    merged = {"name": raw["name"] + ("_smoke" if smoke else ""), "benchmarks": {}}
    for section in raw["benchmarks"]:
        cfg, _ = experiment.load_config(config, smoke, section)
        source = Path(cfg["output_dir"]) / "results.json"
        if source.is_file():
            merged["benchmarks"][section] = json.loads(source.read_text(encoding="utf-8"))
    return merged


def main(argv=None, config: Path = HERE / "config.yaml", results_dir: Path = HERE) -> int:
    """``config`` and ``results_dir`` are this folder's unless the selftest passes its own."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--benchmark", nargs="+", default=None, metavar="SECTION",
                        help="sections of the config's 'benchmarks' to run (default: the config's run_order)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.selftest:
        sys.path.insert(0, str(HERE))
        import selftest
        return selftest.main()

    config = Path(config)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    sections = args.benchmark or list(raw["run_order"])
    unknown = [name for name in sections if name not in raw["benchmarks"]]
    if unknown:
        raise SystemExit(f"not a section of {config}: {unknown}; the sections are {list(raw['benchmarks'])}")
    runners = {name: experiment.select_section(raw, name).get("runner") for name in sections}
    unknown = {name: runner for name, runner in runners.items() if runner not in RUNNERS}
    if unknown:
        raise SystemExit(f"sections with an unknown 'runner': {unknown}; the runners are {list(RUNNERS)}")

    flags = [flag for flag, on in (("--smoke", args.smoke), ("--check", args.check)) if on]
    code = 0
    for name in sections:
        experiment.log(f"section {name} (runner {runners[name]}): started")
        section_code = run_section(RUNNERS[runners[name]], ["--config", str(config), "--section", name, *flags, *rest])
        experiment.log(f"section {name}: exit code {section_code}")
        code = max(code, section_code)

    if not args.check:
        merged = merged_results(config, args.smoke)
        if merged["benchmarks"]:
            target = Path(results_dir) / ("results_smoke.json" if args.smoke else "results.json")
            experiment.write_json(target, merged)
            experiment.log(f"merged results of {list(merged['benchmarks'])}: {target}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
