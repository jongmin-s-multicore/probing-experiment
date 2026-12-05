"""CPU selftest of experiment 031 (CEM tuning on 024's checkpoints): no thread0, no real data, no GPU. Run: run.py --selftest"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main() -> int:
    from lehami.pusht_selftest import tune_selftest

    return tune_selftest(HERE)


if __name__ == "__main__":
    raise SystemExit(main())
