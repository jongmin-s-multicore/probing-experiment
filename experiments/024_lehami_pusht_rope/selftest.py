"""CPU selftest of experiment 024's attempt-3 change (external pair file, waiting, sha256): synthetic fixtures only.

The 024 stages themselves are not tested here (no thread0, no data, no GPU). Run: run.py --selftest
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main() -> int:
    from lehami.pusht_selftest import attempt3_selftest

    return attempt3_selftest(HERE)


if __name__ == "__main__":
    raise SystemExit(main())
