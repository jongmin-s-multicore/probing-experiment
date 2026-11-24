"""Experiment 021 glue. Imports (never modifies) 020 (base, calib, extract, readouts, metrics, prep, stages, driver), 002 and 018. numpy + yaml only at module level. Python 3.9 compatible.
020's modules read paths["cache020"], paths["exp"], paths["results_dir"], paths["logs"], paths["data"]: resolve_paths below points them at 021 (cache020 -> EXP021_CACHE) and at the 020 data dir (action_stats.json, read only)."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
EXPS = EXP_DIR.parent
EXP020 = EXPS / "020_spatial_drift"
for _p in (EXP_DIR / "src", EXP020 / "src", EXPS / "018_size_oracle_cond" / "src", EXPS / "002_single_size_sweep" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp020 import base as B20  # noqa: E402

log, write_json, read_json, set_seed = B20.log, B20.write_json, B20.read_json, B20.set_seed
EXIT_PREFLIGHT = B20.EXIT_PREFLIGHT
K_FRAMES, HORIZON, P_TOK, GRID, D_VIS = B20.K_FRAMES, B20.HORIZON, B20.P_TOK, B20.GRID, B20.D_VIS
READOUTS = B20.READOUTS                      # ["rd", "rp_all9", "rp_ind", "rk"]
PATCH_READOUTS = B20.PATCH_READOUTS          # ["rp_all9", "rp_ind", "rk"]
COUNTED = {"RD": "rd", "RK": "rk"}           # the two readouts of the main verdict (design doc)
ARMS_MAIN = ["full", "B_only", "C_only", "perm", "gauss", "own"]
ARM_LABELS_SCALED = ["B_x0.5", "B_x2", "C_x0.5", "C_x2"]            # exploratory


def scaled_arm_names(cfg):
    out = []
    for comp in ("B", "C"):
        for s in cfg["arms"]["scales"]:
            out.append("%s_x%g" % (comp, s))
    return out


def all_arms(cfg):
    """Perturbed arms in a fixed order; 'base' (unperturbed real tokens) is stored besides them."""
    return ARMS_MAIN + scaled_arm_names(cfg)


def load_config(path=None):
    return B20.C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def load_cfg020(cfg):
    return B20.C2.load_config((EXPS.parent / cfg["reproduction"]["config020"]).resolve())


def load_cfg002(cfg):
    return B20.load_cfg002(cfg)


def resolve_paths(cfg, env=None):
    p = B20.resolve_paths(cfg, env)
    p["exp"], p["logs"], p["results_dir"] = EXP_DIR, EXP_DIR / "logs", EXP_DIR / "results"
    p["data"] = EXP020 / "data"                          # action_stats.json (read only; part of the code bundle)
    p["data021"] = EXP_DIR / "data"
    p["cache021"] = p["cache020"]
    return p


def tokens_dir(paths):
    return B20.tokens_dir(paths)


def run_name_21(cfg, cond, seed):
    return B20.run_name(cfg, cond, seed)


def out_dir(paths, smoke):
    return Path(paths["results_dir"]) / ("smoke" if smoke else "main")


def cache_dir(paths, smoke):
    return B20.cache020_dir(paths, smoke)


def config_sha256(cfg):
    return hashlib.sha256(Path(cfg["_config_path"]).read_bytes()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def provenance(env=None):
    """Strings passed in by the Colab driver (no git there): git commit of the code that was bundled, and the sha256 of the code bundle tarball."""
    env = os.environ if env is None else env
    return {"git_commit_passed_in": env.get("EXP021_GIT_COMMIT") or None, "code_bundle_sha256": env.get("EXP021_CODE_BUNDLE_SHA256") or None}


SHARED_SECTIONS = ["levels", "conditions", "train_seeds", "horizon", "base", "models", "folds", "readout_impl", "regions", "calibration"]


def config_checks(cfg, cfg2, cfg20):
    """(name, ok, detail). Everything the code assumes about config consistency, including equality with the 020 config of every shared section and of c3_tol."""
    out = []

    def add(n, ok, d=""):
        out.append((n, bool(ok), d))
    for s in SHARED_SECTIONS:
        add("section %s equals 020 config" % s, cfg[s] == cfg20[s])
    add("c3_tol equals 020 c3_tol (0.1)", cfg["criteria"]["c3_tol"] == cfg20["criteria"]["c3_tol"] == 0.1)
    add("seeds explicit (seed, bootstrap 20, calibration, arms)", cfg.get("seed") is not None and cfg["bootstrap"]["seed"] == 20 and cfg["bootstrap"]["n"] == 2000
        and cfg["bootstrap"]["seed"] == cfg20["bootstrap"]["seed"] and cfg["bootstrap"]["n"] == cfg20["bootstrap"]["n"]
        and all(cfg["arms"][k] is not None for k in ("perm_seed", "gauss_seed", "own_seed")) and cfg["calibration"]["seed"] is not None)
    add("pilot flag is bool", isinstance(cfg.get("pilot"), bool))
    add("approved.hypothesis / approved.gpu are bool", isinstance(cfg["approved"].get("hypothesis"), bool) and isinstance(cfg["approved"].get("gpu"), bool))
    add("verdict cell definition (single_ind, a026, k 8/12, RD+RK, seeds 0-2)", cfg["verdict"] == {"condition": "single_ind", "level": "a026", "ks": [8, 12], "readouts": ["RD", "RK"], "seeds": [0, 1, 2]})
    add("verdict level is the 020 fill level and ks are 020 ks", cfg["verdict"]["level"] == cfg["calibration"]["fill_level"] and set(cfg["verdict"]["ks"]) <= set(cfg["calibration"]["ks"]))
    add("reproduction tol is 1e-3", cfg["reproduction"]["tol"] == 1e-3)
    add("chessboard distance 2", cfg["split"]["chessboard_dist"] == 2)
    add("smoke is 2 items x 1 model", len(cfg["smoke"]["eval_episodes"]) == 2 and len(cfg["smoke"]["runs"]) == 1 and len(cfg["smoke"]["ks"]) == 1)
    add("002 num_hist 1, frameskip 5", cfg2["train"]["num_hist"] == 1 and cfg2["data_impl"]["frameskip"] == 5)
    return out


def flag_problems(cfg, cfg20=None):
    """Reasons a MAIN run must be refused (empty list = allowed): pilot must be false, approved.hypothesis and approved.gpu must be true, c3_tol must equal 020's."""
    bad = []
    if cfg.get("pilot") is not False:
        bad.append("config pilot is %r, the main run needs pilot: false" % (cfg.get("pilot"),))
    ap = cfg.get("approved", {})
    if ap.get("hypothesis") is not True:
        bad.append("config approved.hypothesis is %r, the main run needs true" % (ap.get("hypothesis"),))
    if ap.get("gpu") is not True:
        bad.append("config approved.gpu is %r, the main run needs true" % (ap.get("gpu"),))
    if cfg.get("criteria", {}).get("c3_tol") != 0.1:
        bad.append("config criteria.c3_tol is %r, must stay 0.1" % (cfg.get("criteria", {}).get("c3_tol"),))
    if cfg20 is not None and cfg.get("criteria", {}).get("c3_tol") != cfg20["criteria"]["c3_tol"]:
        bad.append("c3_tol differs from the 020 config")
    return bad


def attempts_check(cfg, paths, key):
    return B20.attempts_check(cfg, paths, key)
