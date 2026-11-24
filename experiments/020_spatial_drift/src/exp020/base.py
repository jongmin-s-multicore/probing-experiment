"""Experiment 020 glue. Imports (never modifies) 002 (common, model_io, masks) and 018 (evalcore: build_z, set_cond_slot, open_loop).
numpy + yaml only at module level (no torch). Python 3.9 compatible."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
EXPS = EXP_DIR.parent
for _p in (EXPS / "002_single_size_sweep" / "src", EXPS / "018_size_oracle_cond" / "src", EXP_DIR / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp002 import common as C2  # noqa: E402

log, write_json, read_json, ConfigNull, set_seed = C2.log, C2.write_json, C2.read_json, C2.ConfigNull, C2.set_seed

EXIT_PREFLIGHT = 4
K_FRAMES = 13          # macro frames 0..12
HORIZON = 12
P_TOK = 196
GRID = 14
PATCH_PX = 16          # 224 / 14
D_VIS = 384
PATCH_AREA_PX = PATCH_PX * PATCH_PX
READOUTS = ["rd", "rp_all9", "rp_ind", "rk"]          # storage names. RD = decoder + HSV; RP = prototype score; RK = patch kNN


def counted_readouts(cfg):
    """The three readouts that count for validity / verdicts: RD, RP (= the judged prototype version, config readout_impl.judged_rp_version), RK. The other prototype version is reported only."""
    return {"RD": "rd", "RP": "rp_" + cfg["readout_impl"]["judged_rp_version"], "RK": "rk"}


PATCH_READOUTS = ["rp_all9", "rp_ind", "rk"]
MODES = ["ol_feedback", "ol_reset", "tf1", "noise"]


def load_config(path=None):
    return C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def load_cfg002(cfg):
    return C2.load_config((EXPS.parent / cfg["base"]["config002"]).resolve())


def resolve_paths(cfg, env=None):
    env = os.environ if env is None else env
    p = cfg["paths"]
    return {
        "exp": EXP_DIR, "logs": EXP_DIR / "logs", "results_dir": EXP_DIR / "results", "data": EXP_DIR / "data",
        "acwm_src": Path(env.get(p["acwm_src_env"], p["default_acwm_src"])).expanduser(),
        "cache002": Path(env.get(p["cache002_env"], p["default_cache002"])).expanduser(),
        "cache020": Path(env.get(p["cache020_env"], p["default_cache020"])).expanduser(),
        "train002": Path(env.get(p["train002_env"], p["default_train002"])).expanduser(),
    }


def tokens_dir(paths):
    return Path(paths["cache002"]) / "q1_tokens"


def run_name(cfg, cond, seed):
    return cfg["models"]["run_name_pattern"].format(cond=cond, seed=int(seed))


def run_dir(paths, cfg, cond, seed):
    return Path(paths["train002"]) / "outputs" / run_name(cfg, cond, seed)


def out_dir(paths, smoke):
    return Path(paths["results_dir"]) / ("smoke" if smoke else "main")


def cache020_dir(paths, smoke):
    return Path(paths["cache020"]) / ("smoke" if smoke else "main")


def config_sha256(cfg):
    return hashlib.sha256(Path(cfg["_config_path"]).read_bytes()).hexdigest()


def attempts_check(cfg, paths, key):
    p = Path(paths["results_dir"]) / "attempts.json"
    d = read_json(p) if p.exists() else {}
    n = int(d.get(key, 0))
    if n >= int(cfg["run"]["max_attempts"]):
        raise RuntimeError("%s failed %d times in a row (limit %d, CLAUDE.md). Stop and report the cause from logs/. A human may delete the entry in %s." % (key, n, cfg["run"]["max_attempts"], p))
    return n


def code_version(exp_dir=EXP_DIR):
    import subprocess

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(exp_dir)] + list(a), capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    head = git("rev-parse", "HEAD")
    st = git("status", "--porcelain", "--", "run.py", "config.yaml", "src", "colab") if head else None
    return {"git_head": head, "git_status_dirty": (bool(st) if head else None)}


def level_index(rows, levels):
    import numpy as np
    return np.array([levels.index(r["level"]) for r in rows], dtype=np.int64)


def fold_of(rows):
    """fold = rank_in_level % 2 (config folds.rule). Params fit on fold sf are used for episodes with fold 1 - sf."""
    import numpy as np
    return np.array([int(r["rank_in_level"]) % 2 for r in rows], dtype=np.int64)


def config_checks(cfg, cfg2):
    """(name, ok, detail) list. Everything the code assumes about config consistency."""
    out = []

    def add(n, ok, d=""):
        out.append((n, bool(ok), d))
    add("levels equal the 002 config", cfg["levels"] == cfg2["data"]["levels"])
    add("conditions are 002 (a) single_ind and (b) multi_60_ind_160", cfg["conditions"] == ["single_ind", "multi_60_ind_160"] and all(c in [x["name"] for x in cfg2["conditions"]["list"]] for c in cfg["conditions"]))
    add("seeds 0,1,2 and horizon 12", list(cfg["train_seeds"]) == [0, 1, 2] and cfg["horizon"] == 12)
    add("approved criteria unchanged (0.2, [0.9,1.1], [0.8,1.2], 0.1, 2)", cfg["criteria"]["slope_drop_min"] == 0.2 and list(cfg["criteria"]["c1_band"]) == [0.9, 1.1]
        and list(cfg["criteria"]["c2_band"]) == [0.8, 1.2] and cfg["criteria"]["c3_tol"] == 0.1 and cfg["criteria"]["min_valid_readouts"] == 2)
    add("pilot flag is bool and seed set", isinstance(cfg.get("pilot"), bool) and cfg.get("seed") is not None and cfg["bootstrap"]["seed"] is not None and cfg["calibration"]["seed"] is not None)
    add("judged RP version in {all9, ind}", cfg["readout_impl"]["judged_rp_version"] in ("all9", "ind"))
    add("folds n == 2", cfg["folds"]["n"] == 2)
    add("primary mode is in modes.all", cfg["modes"]["primary"] in cfg["modes"]["all"] and cfg["modes"]["secondary"] in cfg["modes"]["all"])
    add("002 num_hist 1, frameskip 5", cfg2["train"]["num_hist"] == 1 and cfg2["data_impl"]["frameskip"] == 5)
    add("calibration ks within 1..12", all(1 <= k <= 12 for k in cfg["calibration"]["ks"]))
    add("approved gpu_main_extract is false until a human sets it", cfg["approved"]["gpu_main_extract"] in (True, False))
    return out
