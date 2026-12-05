"""실험 진입점 템플릿. config.yaml 을 읽어 시드를 고정하고 results.json 을 기록한다."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent


def load_config(path: pathlib.Path | None = None) -> dict:
    cfg_path = pathlib.Path(path) if path else HERE / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def write_json_atomic(obj: dict, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=pathlib.Path, default=None, help="config.yaml 경로")
    ap.add_argument("--dry-run", action="store_true", help="실행 계획만 출력")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    if args.dry_run:
        print(f"[dry-run] name={cfg.get('name')!r} seed={seed}")
        return 0

    results = {"experiment": cfg.get("name", ""), "seed": seed, "metrics": {}, "notes": ""}
    write_json_atomic(results, HERE / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
