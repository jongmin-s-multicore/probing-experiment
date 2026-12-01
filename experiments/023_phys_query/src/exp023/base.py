"""Experiment 023 glue. Re-uses 002 (common, data, model_io, masks) and 018 (mixed_level_map, build_manifest, eval_rows, evalcore.e_curve) UNMODIFIED (import only).
numpy + yaml only at module level (no torch). Python 3.9 compatible."""
from __future__ import annotations

import hashlib
import math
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
ARMS = ["N-ft", "Q", "Q-obj"]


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
        "train_base": Path(env.get(p["train_env"], str(work / "train_runs_023"))).expanduser(),
        "train002": Path(env.get(p["train002_env"], str(work / "train_runs"))).expanduser(),
        "cache": Path(env.get(p["cache_env"], p["default_cache"])).expanduser(),
        "work": work,
    }


def run_name(arm, seed, smoke=False):
    return "exp023%s_%s_s%d" % ("smoke" if smoke else "", arm, int(seed))


def run_dir(paths, name):
    return Path(paths["train_base"]) / "outputs" / name


def base_run_dir(paths, cfg, seed):
    return Path(paths["train002"]) / "outputs" / cfg["base"]["run_name_pattern"].format(seed=int(seed))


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


def mixed_level_map(levels, seed):
    from exp018.base import mixed_level_map as f
    return f(levels, seed)


def approval_problem(cfg, stage, smoke):
    """None if allowed. GPU stages on real data need approved.gpu_smoke (smoke) / approved.gpu_main (main) = true (also for --dry-run: no exemption). Returns a message otherwise."""
    if stage not in ("cache", "train", "evaluate"):
        return None
    flag = "gpu_smoke" if smoke else "gpu_main"
    if cfg.get("approved", {}).get(flag) is not True:
        return "stage '%s' (%s) is refused: config approved.%s is not true (CLAUDE.md: GPU runs need human approval)" % (stage, "smoke" if smoke else "main", flag)
    return None


def consistency_checks(cfg, cfg2):
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))
    b, t = cfg["base"], cfg["train"]
    add("base num_hist 1, num_pred 1, frameskip 5, batch 24, predictor lr 5e-5 equal to the 002 config",
        b["num_hist"] == 1 == cfg2["train"]["num_hist"] and b["num_pred"] == cfg2["train_impl"]["num_pred"] == 1 and b["frameskip"] == cfg2["data_impl"]["frameskip"] == 5
        and t["batch_size"] == cfg2["train"]["batch_size"] == 24 and t["lr_predictor"] == cfg2["train_impl"]["predictor_lr"] == 5e-5)
    add("steps 5571 = 3 x 1857, batch 24, lrs predictor 5e-5, action/proprio encoders 5e-4, query 1e-4 (design doc 2.6)", t["steps"] == 3 * t["steps_per_epoch_expected"] == 5571 and t["steps_per_epoch_expected"] == 1857
        and t["lr_action_encoder"] == t["lr_proprio_encoder"] == 5e-4 and t["lr_query"] == 1e-4 and t["wd_query"] == 0.01)
    add("arms [N-ft, Q, Q-obj]; finetune seeds [0,1,2]; query init 23000 + seed", list(cfg["arms"]) == ARMS and list(cfg["finetune_seeds"]) == [0, 1, 2] and t["query_init_seed_base"] == 23000)
    add("900 training episodes = 3 levels x 300; split 0.9 / seed 42 as 002", cfg["data"]["train_levels"] == cfg2["data"]["train_levels_b"] and cfg["data"]["episodes_per_level_train"] == 300
        and b["split_ratio"] == 0.9 and b["val_split_seed"] == cfg2["data_impl"]["val_split_seed"] == 42)
    add("levels and strata match the 002 config", cfg["data"]["levels"] == cfg2["data"]["levels"] and sorted(cfg["data"]["strata"]["interp"]) == sorted(cfg2["data"]["roles"]["interp"])
        and sorted(cfg["data"]["strata"]["extrap"]) == sorted(cfg2["data"]["roles"]["extrap"]))
    q = cfg["query"]
    add("query: K=4, d=384, 4 heads, grid 14, z 16, out 10 (= proprio_emb_dim)", (q["n_queries"], q["d_model"], q["n_heads"], q["grid"], q["z_dim"], q["out_dim_expected"]) == (4, 384, 4, 14, 16, 10)
        and q["obj_mask"]["coverage_min"] == 0.25)
    add("eval: horizon 12, visual 384 only, test 100 per level, 9 levels", cfg["eval"]["horizon"] == 12 and cfg["eval"]["d_visual"] == 384 and cfg["data"]["eval_episodes_per_level"] == 100 and len(cfg["data"]["levels"]) == 9)
    c = cfg["criteria"]
    add("criteria: a -0.05, b 0.5 / 0.5, c -0.02, e1 -0.05, 3 seeds, bootstrap 2000 seed 20231201", (c["a_rel"], c["b_gain_fraction"], c["b_within_fraction"], c["c_rel"], c["e1_rel"], c["n_seeds_required"]) == (-0.05, 0.5, 0.5, -0.02, -0.05, 3)
        and c["bootstrap"]["n"] == 2000 and c["bootstrap"]["seed"] == 20231201)
    add("seeds explicit (global, cross-level swap 18001, bootstrap)", cfg.get("seed") is not None and cfg["eval"]["swap_cross_level"]["seed"] == 18001)
    add("pilot flag and approval flags are bool", isinstance(cfg.get("pilot"), bool) and all(isinstance(cfg["approved"].get(k), bool) for k in ("gpu_smoke", "gpu_main")))
    return out
