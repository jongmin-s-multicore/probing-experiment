"""Entry point of this experiment: runs ``lehami.dmc_runner`` with this folder's config.yaml.

    source thread0/repro/env.sh                                   # pod / thread0 environment
    python experiments/<this folder>/run.py --selftest            # CPU, without real data and without thread0
    python experiments/<this folder>/run.py --check               # packages, rendering backend, dependency files (WAITING: exit code 2)
    python experiments/<this folder>/run.py --smoke --gpu 0       # every stage, tiny settings -> results_smoke.json (reads the smoke outputs of the data experiment)
    python experiments/<this folder>/run.py --gpu 0               # full run (needs approved: true) -> results.json

Other arguments: --stages, --force, --no_upload, --fetch-deps. Exit code 0 done, 1 failed, 2 waiting for files / not approved.
``--gpu`` sets CUDA_VISIBLE_DEVICES before torch is imported; the seeds run one after the other on that GPU.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        sys.path.insert(0, str(HERE))
        import selftest

        return selftest.main([a for a in argv if a != "--selftest"])
    if "--gpu" in argv:  # before torch is imported
        os.environ["CUDA_VISIBLE_DEVICES"] = argv[argv.index("--gpu") + 1]
    from lehami import dmc_runner
    from lehami.experiment import load_config

    smoke = "--smoke" in argv
    code = dmc_runner.main(["--config", str(HERE / "config.yaml"), *argv])
    cfg, _ = load_config(HERE / "config.yaml", smoke)
    name = "results_smoke.json" if smoke else "results.json"
    source = Path(cfg["output_dir"]) / name
    if "--check" not in argv and source.is_file():
        shutil.copyfile(source, HERE / name)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
