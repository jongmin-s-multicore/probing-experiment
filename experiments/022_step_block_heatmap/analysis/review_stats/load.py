from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parents[1]
EXP_ROOT = EXP_DIR.parent
DEFAULT_CACHE_MAIN = Path(os.environ.get("EXP022_REVIEW_MAIN", str(Path.home() / "mylab_cache" / "exp022" / "main_dl" / "out022" / "main")))

CONDS = ["single_ind", "multi_60_ind_160"]
MODES = ["OL", "TF", "RST"]
NODES = ["h0", "h1", "h2", "h3", "h4", "h5", "h6", "out"]

with open(EXP_DIR / "results.json", encoding="utf-8") as _f:
    R = json.load(_f)


def arr(probe: str, cond: str, key: str) -> np.ndarray:
    """-> (3seeds, 3modes, 12 steps, nodes)"""
    return np.array([R["cells"][probe][f"exp002_{cond}_s{s}"][key] for s in range(3)], float)
