"""CPU-only selftest/smoke entry point for experiment 032.

The full Push-T protocol in config.yaml includes stages and planner arms which are
not implemented by the current lehami.experiment runner. This entry point only
offers a synthetic CPU workflow; it never starts a real-data or GPU run.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="run the CPU-only synthetic integration test")
    mode.add_argument("--smoke", action="store_true", help="alias for the CPU-only synthetic integration test")
    mode.add_argument("--check", action="store_true", help="check the config and runner wiring only")
    args = parser.parse_args(argv)

    if args.check:
        import yaml

        cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
        if cfg.get("approved") is not False:
            raise SystemExit("refusing: this candidate must remain approved: false")
        if cfg.get("name") != HERE.name or not cfg.get("seeds"):
            raise SystemExit("config name/seeds do not match this experiment folder")
        print(f"CHECK PASSED: {HERE.name}; approved=false; seeds={cfg['seeds']}")
        planned = set(cfg.get("stages", [])) - {"train", "evaluate", "plan"}
        if planned:
            print(f"NOT IMPLEMENTED by lehami.experiment: {', '.join(sorted(planned))}")
        print("No data, thread0, GPU, or experiment stages were accessed.")
        return 0

    # Hide CUDA before importing torch in the selftest and force device=cpu in its
    # temporary config. Both --selftest and --smoke use synthetic fixtures only.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import sys

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(HERE))
    import selftest

    return selftest.main()


if __name__ == "__main__":
    raise SystemExit(main())
