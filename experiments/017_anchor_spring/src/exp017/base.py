"""Experiment 017 glue. Re-uses 002 (exp002.common/data/probes/stats/directions/masks/model_io/evalgrid) UNMODIFIED (import only).
numpy + yaml only at module level (no torch). Python 3.9 compatible."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
EXP002_DIR = EXP_DIR.parent / "002_single_size_sweep"
for p in (EXP002_DIR / "src",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from exp002 import common as C2  # noqa: E402

log, write_json, read_json, ConfigNull, set_seed = C2.log, C2.write_json, C2.read_json, C2.ConfigNull, C2.set_seed

EXIT_PREFLIGHT = 4
VARIANTS_MAIN = ["M0", "M1", "M2", "M3", "M2-rand", "M2-nosup", "M3-remask"]
# what each variant uses (single source of truth; selftest checks it against the config)
VARIANT_SPEC = {
    "M0":        {"anchor": None,      "pos_in": None,        "coord": False, "spring": False, "weighted": False},
    "M1":        {"anchor": None,      "pos_in": None,        "coord": False, "spring": False, "weighted": True},
    "M2":        {"anchor": "cloth",   "pos_in": "tracked",    "coord": True,  "spring": False, "weighted": False},
    "M3":        {"anchor": "cloth",   "pos_in": "tracked",    "coord": True,  "spring": True,  "weighted": False, "rest": "per_edge"},
    "M2-rand":   {"anchor": "random",  "pos_in": "static",     "coord": False, "spring": False, "weighted": False},
    "M2-nosup":  {"anchor": "cloth",   "pos_in": "static",     "coord": False, "spring": False, "weighted": False},
    "M3-remask": {"anchor": "remask",  "pos_in": "per_frame",  "coord": False, "spring": True,  "weighted": False, "rest": "scalar"},
}


def load_config(path=None):
    return C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def load_cfg002(cfg):
    return C2.load_config((EXP_DIR.parent.parent / cfg["base"]["config002"]).resolve())


def default_results_dir():
    return EXP_DIR / "results"


def resolve_paths(cfg, env=None):
    env = os.environ if env is None else env
    p = cfg["paths"]
    g = lambda k, d: Path(env.get(p[k], p[d])).expanduser()
    return {"exp": EXP_DIR, "logs": EXP_DIR / "logs", "results_dir": default_results_dir(),
            "acwm_src": g("acwm_src_env", "default_acwm_src"), "data_root": g("dataset_env", "default_dataset"),
            "cache002": g("cache002_env", "default_cache002"), "cache017": g("cache017_env", "default_cache017")}


def attempts_check(cfg, paths, key):
    """Retry guard (CLAUDE.md: max 3). Returns consecutive failures recorded for key in <results_dir>/attempts.json; raises at the limit."""
    p = paths["results_dir"] / "attempts.json"
    d = C2.read_json(p) if p.exists() else {}
    n = int(d.get(key, 0))
    mx = int(cfg["run"]["max_attempts"])
    if n >= mx:
        raise RuntimeError("%s failed %d times in a row (limit %d, CLAUDE.md). Stop and report the cause from logs/. A human may delete the entry in %s to allow another try." % (key, n, mx, p))
    return n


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
    return {"git_head": head, "git_status_dirty": (bool(st) if head else None), "git_status_paths_checked": chk, "git_status_porcelain": (st.splitlines() if st else [])}


def lam_tag(lc, ls):
    return "c%g_s%g" % (lc, ls)


def run_tag(variant, seed, lc=None, ls=None, pilot=False):
    t = "%s_s%d" % (variant, int(seed))
    if lc is not None or ls is not None:
        t += "_" + lam_tag(lc if lc is not None else 0, ls if ls is not None else 0)
    return ("pilot_" if pilot else "") + t


def thresholds(cfg):
    return dict(cfg["eval"]["thresholds"])


def consistency_checks(cfg, cfg2):
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))
    b = cfg["base"]
    add("base.condition == multi_60_ind_160 (user-confirmed (b))", b["condition"] == "multi_60_ind_160")
    add("base num_hist 1, num_pred 1, frameskip 5, batch 24, predictor_lr 5e-5, epochs 15 equal to 002 config",
        b["num_hist"] == 1 == cfg2["train"]["num_hist"] and b["num_pred"] == cfg2["train_impl"]["num_pred"] == 1 and b["frameskip"] == cfg2["data_impl"]["frameskip"] == 5
        and b["batch_size"] == cfg2["train"]["batch_size"] == 24 and b["predictor_lr"] == cfg2["train_impl"]["predictor_lr"] == 5e-5 and b["epochs"] == cfg2["train"]["epochs"] == 15)
    add("train seeds [0,1,2] (user-confirmed)", list(cfg["train_seeds"]) == [0, 1, 2] == list(cfg["train"]["seeds"]))
    add("variants list == 7 main variants", list(cfg["variants"]) == VARIANTS_MAIN)
    add("controls list", list(cfg["controls"]) == ["random_init_anchor", "label_shuffle", "mask_hull_baseline"])
    add("anchor K=32, n_spring=6", cfg["anchor"]["K"] == 32 and cfg["anchor"]["n_spring"] == 6)
    add("anchor.train_unroll == 1 (only 1-step teacher forcing implemented)", cfg["anchor"]["train_unroll"] == 1)
    add("loss grids {0.1,1,10}", list(cfg["loss"]["lambda_c_grid"]) == [0.1, 1, 10] == list(cfg["loss"]["lambda_s_grid"]))
    add("M1 weights cloth 2 / boundary 4 / background 1 (user-confirmed)", cfg["loss"]["m1_weights"] == {"cloth": 2.0, "boundary": 4.0, "background": 1.0})
    add("spring_2d == hinge_all_plus_symmetric_initial", cfg["loss"]["spring_2d"] == "hinge_all_plus_symmetric_initial")
    add("stage0 path order == [P0], no generator", list(cfg["stage0"]["path_order"]) == ["P0"] and cfg["stage0"]["generator"] is None)
    add("eval t_ahead [1,4,8], primary split extrap", list(cfg["eval"]["t_ahead"]) == [1, 4, 8] and cfg["eval"]["primary_split"] == "extrap")
    add("thresholds keys present", set(cfg["eval"]["thresholds"]) == {"r2_drop_diff", "slope_diff", "z_mse_rel"})
    add("pilot flag is bool", isinstance(cfg.get("pilot"), bool))
    add("seed explicit (global, bootstrap, fresh probe, stage0 sample)", all(x is not None for x in (cfg.get("seed"), cfg["eval"]["bootstrap"]["seed"], cfg["eval"]["fresh_probe"]["seed"], cfg["stage0"]["cpu_sample"]["seed"])))
    add("split roles match 002 config", sorted(cfg["data"]["splits"]["train"]) == sorted(cfg2["data"]["train_levels_b"]) and sorted(cfg["data"]["splits"]["extrap"]) == sorted(cfg2["data"]["roles"]["extrap"])
        and sorted(cfg["data"]["splits"]["interp"]) == sorted(cfg2["data"]["roles"]["interp"]))
    add("variant spec uses only config variants", set(VARIANT_SPEC) == set(cfg["variants"]))
    return out
