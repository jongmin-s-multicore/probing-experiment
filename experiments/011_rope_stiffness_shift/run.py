"""Experiment 011 entry point (rope stiffness shift). Validates config and required Drive paths before running."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent


def load_config(path: pathlib.Path | None = None) -> dict:
    cfg_path = pathlib.Path(path) if path else HERE / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_config(cfg: dict) -> list[str]:
    problems = []
    env_cfg = cfg.get("env") or {}
    for key in ("drive_pyflex_dir", "drive_ckpt_path", "drive_data_dir"):
        if not str(env_cfg.get(key) or "").strip():
            problems.append(f"env.{key} is empty in config.yaml")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", nargs="?", default="check", choices=["check"])
    ap.add_argument("--config", type=pathlib.Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    problems = check_config(cfg)
    info = {
        "experiment": cfg.get("name"),
        "pilot": cfg.get("pilot"),
        "seed": seed,
        "theta": cfg.get("theta"),
        "missing_prerequisites": problems,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
