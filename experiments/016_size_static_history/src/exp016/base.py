"""Experiment 016 glue. Re-uses 002 (exp002.common: config loader, logging, json, attempts) UNMODIFIED (import only). numpy + yaml only at module level (no torch).
Python 3.9 compatible."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
EXP002_DIR = EXP_DIR.parent / "002_single_size_sweep"
EXP004_DIR = EXP_DIR.parent / "004_depth_truncation"
EXP005_DIR = EXP_DIR.parent / "005_inductive_bias_probe"
for p in (EXP002_DIR / "src", EXP004_DIR / "src", EXP005_DIR / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from exp002 import common as C2  # noqa: E402

log, write_json, read_json, ConfigNull, set_seed = C2.log, C2.write_json, C2.read_json, C2.ConfigNull, C2.set_seed

EXIT_PREFLIGHT = 4
LOCK_KEYS = ["data", "windows", "representations", "success", "protocols", "readout", "controls"]     # sections frozen by stage0 (before any representation is opened)


def load_config(path=None):
    return C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def load_cfg002(cfg):
    return C2.load_config((EXP_DIR / cfg["base"]["config002"]).resolve())


def default_results_dir():
    return EXP_DIR / "results"


def resolve_paths(cfg, cfg2=None, env=None):
    env = os.environ if env is None else env
    p = cfg["paths"]
    g = lambda k, d: Path(env.get(p[k], p[d])).expanduser()
    return {"exp": EXP_DIR, "logs": EXP_DIR / "logs", "results_dir": default_results_dir(),
            "cache004": g("cache004_env", "default_cache004"), "cache005": g("cache005_env", "default_cache005"), "cache016": g("cache016_env", "default_cache016"),
            "inputs010": (EXP_DIR / p["inputs010"]).resolve()}


def attempts_check(cfg, paths, key):
    """Retry guard (CLAUDE.md: max 3). Returns the consecutive failures recorded for key in <results_dir>/attempts.json; raises at the limit."""
    p = paths["results_dir"] / "attempts.json"
    d = C2.read_json(p) if p.exists() else {}
    n = int(d.get(key, 0))
    mx = int(cfg["run"]["max_attempts"])
    if n >= mx:
        raise RuntimeError("%s failed %d times in a row (limit %d, CLAUDE.md). Stop and report the cause from logs/. A human may delete the entry in %s to allow another try." % (key, n, mx, p))
    return n


def config_sha256(cfg):
    return hashlib.sha256(Path(cfg["_config_path"]).read_bytes()).hexdigest()


def lock_sha256(cfg):
    """Hash of the config sections frozen by stage0 (windows, thresholds, protocols, readout capacity ...). Analysis stages refuse to run when it differs from stage0's."""
    d = {k: cfg[k] for k in LOCK_KEYS}
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def code_version(exp_dir=EXP_DIR):
    """git HEAD and whether CODE/CONFIG files of this experiment are modified or untracked (results/logs are excluded so that a finished run is not 'dirty' by its own outputs)."""
    import subprocess

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(exp_dir)] + list(a), capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    head = git("rev-parse", "HEAD")
    st = git("status", "--porcelain", "--", "run.py", "config.yaml", "src", "colab", "README.md", "CHANGES.md") if head else None
    return {"git_head": head, "git_status_dirty": (bool(st) if head else None), "git_status_paths_checked": ["run.py", "config.yaml", "src", "colab", "README.md", "CHANGES.md"],
            "git_status_porcelain": (st.splitlines() if st else [])}


def consistency_checks(cfg, cfg2):
    """List of (name, ok, detail): the 2026-11-18 user-confirmed values and agreement with the 002 config."""
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))
    levels = list(cfg2["data"]["levels"])
    add("002 levels == data.levels_expected (9 sizes)", levels == list(cfg["data"]["levels_expected"]) and len(levels) == 9, str(levels))
    add("data.n_train_rows == 3 levels x 300, n_test_rows == 9 levels x 100 (002 Q1 cache row layout)",
        cfg["data"]["n_train_rows"] == len(cfg2["data"]["train_levels_b"]) * cfg2["data"]["train_episodes_per_level"] == 900 and cfg["data"]["n_test_rows"] == 9 * cfg2["data"]["eval_episodes_per_level"] == 900)
    uni = sorted(set(cfg2["frames"]["early_flat"]) | set(cfg2["frames"]["late_deformed"]))
    add("data.cached_frames == sorted union of 002 frames.early_flat + late_deformed", list(cfg["data"]["cached_frames"]) == uni, str(uni))
    add("windows.late == 002 late_deformed [8-11] (user-confirmed), windows.early == 002 early_flat", list(cfg["windows"]["late"]) == list(cfg2["frames"]["late_deformed"]) == [8, 9, 10, 11] and list(cfg["windows"]["early"]) == list(cfg2["frames"]["early_flat"]))
    add("S2 windows: H in {1,2,4} end at the last late frame", list(cfg["windows"]["s2_H"]) == [1, 2, 4] and int(cfg["windows"]["s2_end_frame"]) == cfg["windows"]["late"][-1])
    add("windows.s2_frame0_windows all contain frame 0 (positive control)", all(0 in w for w in cfg["windows"]["s2_frame0_windows"]))
    add("base.condition == multi_60_ind_160 (user-confirmed (b))", cfg["base"]["condition"] == "multi_60_ind_160")
    add("002 train.num_hist == 1", cfg2["train"]["num_hist"] == 1)
    add("representations: train seeds [0,1,2], random-init seed base 1234 (+ train seed), layer pred_out6, patch_mean",
        list(cfg["representations"]["train_seeds"]) == [0, 1, 2] and cfg["representations"]["random_init_seed_base"] == 1234 and cfg["representations"]["layer"] == "pred_out6" and cfg["representations"]["pooling"] == "patch_mean")
    s1, s2 = cfg["success"]["s1"], cfg["success"]["s2"]
    add("success.s1 (user-confirmed 2026-11-18): threshold 0.03, 95% CI lower > 0, all seeds > 0, primary lolo, aux group_cv",
        s1["threshold"] == 0.03 and s1["ci"] == 0.95 and s1["ci_lower_gt"] == 0.0 and s1["all_seeds_gt"] == 0.0 and s1["primary_protocol"] == "lolo" and s1["aux_protocol"] == "group_cv")
    add("success.s2 (user-confirmed 2026-11-18): threshold 0.03, 95% CI lower > 0", s2["threshold"] == 0.03 and s2["ci"] == 0.95 and s2["ci_lower_gt"] == 0.0)
    add("data.eval_part == test (existing test 100 episodes x 9 sizes)", cfg["data"]["eval_part"] == "test")
    add("seeds explicit: global seed, bootstrap seeds, perm seed, protocol seeds", all(x is not None for x in (cfg.get("seed"), s1["bootstrap"]["seed"], s2["bootstrap"]["seed"], cfg["controls"]["perm_null"]["seed"], cfg["protocols"]["group_cv"]["seed"], cfg["controls"]["shuffle_time"]["seed"])))
    add("pilot flag present", "pilot" in cfg)
    return out


def area_ratio_s(cfg2, level):
    return math.log(cfg2["data_impl"]["area_ratio"][level])
