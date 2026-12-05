"""Experiment 019 entry point (feature counterfactuals). Enforces config approval gates before execution."""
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


def approval_problems(cfg: dict) -> list[str]:
    problems = []
    if cfg.get("env") is None:
        problems.append("config env is null")
    approved = cfg.get("approved") or {}
    for key in ("hypothesis", "download_dinov2", "download_ckpt", "gpu"):
        if approved.get(key) is not True:
            problems.append(f"approved.{key} is not true")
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

    problems = approval_problems(cfg)
    info = {
        "experiment": cfg.get("name"),
        "pilot": cfg.get("pilot"),
        "seed": seed,
        "env": cfg.get("env"),
        "approval_problems": problems,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0
    return 0 if not problems else 4


if __name__ == "__main__":
    sys.exit(main())
