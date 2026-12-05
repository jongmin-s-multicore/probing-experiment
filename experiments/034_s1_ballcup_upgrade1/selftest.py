"""CPU selftest of this experiment: runs lehami/dmc_selftest.py (shared by the DMControl experiments)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from lehami import dmc_selftest

    return dmc_selftest.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
