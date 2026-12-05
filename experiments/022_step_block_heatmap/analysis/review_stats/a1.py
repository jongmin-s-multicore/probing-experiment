from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, MODES, arr


def main() -> None:
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    for probe in ("retrained", "fixed_ruler"):
        for cond in CONDS:
            for role in ("unseen", "trained"):
                a = arr(probe, cond, "r2_" + role)
                m = a.mean(0)
                print(probe, cond, role)
                for mi, mn in enumerate(MODES):
                    print(" ", mn)
                    print(m[mi][[0, 1, 2, 5, 8, 11]])
    for cond in CONDS:
        a = arr("transfer", cond, "r2_unseen")
        print("transfer", cond, "unseen")
        print(a.mean(0)[:, :, 0].round(3))
        a = arr("transfer", cond, "r2_trained")
        print("transfer", cond, "trained")
        print(a.mean(0)[:, :, 0].round(3))


if __name__ == "__main__":
    main()
