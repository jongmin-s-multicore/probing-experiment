"""Experiment 018 glue. Re-uses 002 (common, data, model_io, trainrun, budget, masks) and 004 (deep.random_init_predictor / ModelView) UNMODIFIED (import only).
numpy + yaml only at module level (no torch). Python 3.9 compatible."""
from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
EXPS = EXP_DIR.parent
for _p in (EXPS / "002_single_size_sweep" / "src", EXPS / "004_depth_truncation" / "src", EXP_DIR / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp002 import common as C2  # noqa: E402

log, write_json, read_json, ConfigNull, set_seed = C2.log, C2.write_json, C2.read_json, C2.ConfigNull, C2.set_seed

EXIT_PREFLIGHT = 4
RESUME_PATCH = EXPS / "002_single_size_sweep" / "colab" / "train_resume.patch"


def load_config(path=None):
    return C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def load_cfg002(cfg):
    return C2.load_config((EXPS.parent / cfg["base"]["config002"]).resolve())


def resolve_paths(cfg, env=None):
    env = os.environ if env is None else env
    p = cfg["paths"]
    work = Path(env.get(p["work_env"], p["default_work"])).expanduser()
    return {
        "exp": EXP_DIR, "logs": EXP_DIR / "logs", "results_dir": EXP_DIR / "results",
        "acwm_src": Path(env.get(p["acwm_src_env"], p["default_acwm_src"])).expanduser(),
        "data_root": Path(env.get(p["data_env"], p["default_data"])).expanduser(),
        "train_base": Path(env.get(p["train_env"], str(work / "train_runs_018"))).expanduser(),
        "train002": Path(env.get(p["train002_env"], str(work / "train_runs"))).expanduser(),
        "cache": Path(env.get(p["cache_env"], p["default_cache"])).expanduser(),
        "work": work,
    }


def run_name(arm, seed, smoke=False):
    return "exp018%s_%s_s%d" % ("smoke" if smoke else "", arm, int(seed))


def run_dir(paths, name):
    return Path(paths["train_base"]) / "outputs" / name


def run002_dir(paths, cfg, seed):
    return Path(paths["train002"]) / "outputs" / cfg["stage0"]["g_checkpoints"]["run_name_pattern"].format(seed=int(seed))


def config_sha256(cfg):
    return hashlib.sha256(Path(cfg["_config_path"]).read_bytes()).hexdigest()


def code_version(exp_dir=EXP_DIR):
    import subprocess

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(exp_dir)] + list(a), capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    head = git("rev-parse", "HEAD")
    chk = ["run.py", "config.yaml", "src", "colab", "README.md", "CHANGES.md"]
    st = git("status", "--porcelain", "--", *chk) if head else None
    return {"git_head": head, "git_status_dirty": (bool(st) if head else None), "git_status_porcelain": (st.splitlines() if st else [])}


# ------------------------------------------------------------------------------------------------ condition values (pure python)
def cond_value(cfg, cfg002, level):
    """c = scale * log(nominal area ratio) + offset: a fixed transform from config (no data statistics)."""
    c = cfg["cond"]
    return float(c["scale"]) * math.log(cfg002["data_impl"]["area_ratio"][level]) + float(c["offset"])


def cond_table(cfg, cfg002):
    return {l: cond_value(cfg, cfg002, l) for l in cfg["data"]["levels"]}


def train_mean_cond(cfg, cfg002):
    """Episode-weighted mean of c over the training episodes (300 per training level)."""
    t = cond_table(cfg, cfg002)
    ls = cfg["data"]["train_levels"]
    return sum(t[l] for l in ls) / len(ls)


def check_level_conds(table, levels):
    """(a): the condition value differs between all levels (assert). Returns min pairwise gap."""
    vals = [table[l] for l in levels]
    gaps = [abs(a - b) for i, a in enumerate(vals) for b in vals[i + 1:]]
    assert len(set(round(v, 12) for v in vals)) == len(vals), "condition values are not distinct across levels: %s" % table
    return min(gaps)


def mixed_level_map(levels, seed):
    """Seeded derangement of the levels: level -> other level whose condition value its episodes receive."""
    import numpy as np
    rng = np.random.RandomState(int(seed))
    n = len(levels)
    for _ in range(100000):
        p = rng.permutation(n)
        if all(p[i] != i for i in range(n)):
            return {levels[i]: levels[int(p[i])] for i in range(n)}
    raise RuntimeError("no derangement found")


def consistency_checks(cfg, cfg2):
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))
    b = cfg["base"]
    add("base num_hist 1, num_pred 1, frameskip 5, batch 24, predictor_lr 5e-5, epochs 15 equal to the 002 config",
        b["num_hist"] == 1 == cfg2["train"]["num_hist"] and b["num_pred"] == cfg2["train_impl"]["num_pred"] == 1 and b["frameskip"] == cfg2["data_impl"]["frameskip"] == 5
        and b["batch_size"] == cfg2["train"]["batch_size"] == 24 and b["predictor_lr"] == cfg2["train_impl"]["predictor_lr"] == 5e-5 and b["epochs"] == cfg2["train"]["epochs"] == 15)
    add("train seeds [0..4] x arms [N,O] = 10 runs (user-confirmed)", list(cfg["train_seeds"]) == [0, 1, 2, 3, 4] and list(cfg["arms"]) == ["N", "O"])
    add("900 training episodes = 3 levels x 300 (same as 002 (b))", cfg["data"]["train_levels"] == cfg2["data"]["train_levels_b"] and cfg["data"]["episodes_per_level_train"] == 300)
    add("levels and strata match the 002 config", cfg["data"]["levels"] == cfg2["data"]["levels"] and sorted(cfg["data"]["strata"]["interp"]) == sorted(cfg2["data"]["roles"]["interp"])
        and sorted(cfg["data"]["strata"]["extrap"]) == sorted(cfg2["data"]["roles"]["extrap"]))
    t = cond_table(cfg, cfg2)
    gap = check_level_conds(t, cfg["data"]["levels"])
    add("(a) condition values differ across the 9 levels (min gap %.4f), ind = 0" % gap, abs(t["ind"]) < 1e-12 and all(math.isfinite(v) for v in t.values()))
    add("eval uses only the visual 384 dims", cfg["eval"]["d_visual"] == 384 and cfg["eval"]["horizon"] == 12 and cfg["eval"]["start_frame"] == 0)
    add("random-init rule 1234 + train seed", cfg["eval"]["random_init"]["seed_base"] == 1234)
    add("criteria from hypotheses 018: 0.05, 3 sd, 5 seeds", cfg["criteria"]["delta_rel"] == 0.05 and cfg["criteria"]["delta_sd_mult"] == 3.0 and cfg["criteria"]["n_seeds_required"] == 5)
    add("pilot flag is bool", isinstance(cfg.get("pilot"), bool))
    add("seeds explicit (global, mixed)", cfg.get("seed") is not None and cfg["eval"]["mixed"]["seed"] is not None)
    return out
