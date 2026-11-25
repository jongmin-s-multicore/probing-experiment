"""Experiment 022 glue. Puts 002 (probes, evalgrid, stats, model_io, common), 004 (deep) and 006 (lib, stages_an helper) src on sys.path and imports them UNMODIFIED.
numpy/yaml only at module level (torch lazily). Python 3.9 compatible. No interpretation anywhere."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
EXP_DIR = Path(__file__).resolve().parents[2]
EXPS = EXP_DIR.parent
for _p in (EXP_DIR / "src", EXPS / "006_size_readout_reanalysis" / "src", EXPS / "004_depth_truncation" / "src", EXPS / "002_single_size_sweep" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp002 import common as C2  # noqa: E402

log, write_json, read_json, set_seed = C2.log, C2.write_json, C2.read_json, C2.set_seed

MODES = ["open_loop", "teacher_forced", "open_loop_proprio_reset"]
NODES = ["h0", "h1", "h2", "h3", "h4", "h5", "h6", "out"]
D_VIS_DEFAULT = 384


def load_config(path=None):
    return C2.load_config(Path(path) if path else EXP_DIR / "config.yaml")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_cfg002(cfg):
    """002 config (read only). Refuses when its sha256 differs from impl.config002_sha256. probe.kinds / probe.seeds are overridden from THIS config (explicit seeds)."""
    import copy
    p = (EXP_DIR / cfg["impl"]["config002"]).resolve()
    sha = sha256_file(p)
    if cfg["impl"]["config002_sha256"] and sha != cfg["impl"]["config002_sha256"]:
        raise RuntimeError("002 config.yaml sha256 %s differs from impl.config002_sha256; stop" % sha)
    c = copy.deepcopy(C2.load_config(p))
    c["probe"]["kinds"] = [cfg["probe"]["kind"]]
    c["probe"]["seeds"] = [int(s) for s in cfg["probe"]["seeds"]]
    c["_config002_sha256"] = sha
    return c


def run_names(cfg):
    return ["exp002_%s_s%d" % (c, int(s)) for c in cfg["conditions"] for s in cfg["train_seeds"]]


def run_name(cond, seed):
    return "exp002_%s_s%d" % (cond, int(seed))


def parse_run(spec):
    c, s = spec.rsplit(":", 1)
    return c, int(s)


def resolve_paths(cfg, env=None):
    env = os.environ if env is None else env
    e = cfg["impl"]["env"]
    home = Path.home()
    out = Path(env.get(e["out"], str(EXP_DIR / "results"))).expanduser()
    p = {
        "data": Path(env.get(e["data"], str(home / "dinowm_exp002_work" / "exp002_cache" / "q1_tokens"))).expanduser(),
        "train": Path(env.get(e["train"], str(home / "dinowm_exp002_work" / "train_runs" / "outputs"))).expanduser(),
        "acwm_src": Path(env.get(e["acwm_src"], str(home / "acwm_phys_src"))).expanduser(),
        "out": out, "exp": EXP_DIR, "logs": EXP_DIR / "logs",
        "action_stats": (EXP_DIR / cfg["impl"]["action_stats"]).resolve(),
        "ref006": (EXP_DIR / cfg["impl"]["ref006_results"]).resolve(),
    }
    return p


def out_dir(paths, smoke):
    return Path(paths["out"]) / ("smoke" if smoke else "main")


def flag_problems(cfg):
    """Reasons a MAIN run must be refused (empty = allowed)."""
    bad = []
    if cfg.get("pilot") is not False:
        bad.append("config pilot is %r, the main run needs pilot: false" % (cfg.get("pilot"),))
    ap = cfg.get("approved", {})
    if ap.get("registration") is not True:
        bad.append("approved.registration is %r" % (ap.get("registration"),))
    if ap.get("gpu_main") is not True:
        bad.append("approved.gpu_main is %r, the main run needs true (user decision after the smoke cost report)" % (ap.get("gpu_main"),))
    return bad


def config_checks(cfg, cfg2):
    """(name, ok, detail) facts the code assumes about the config."""
    out = []

    def add(n, ok, d=""):
        out.append((n, bool(ok), d))
    add("levels equal 002 levels", list(cfg["levels"]) == list(cfg2["data"]["levels"]))
    add("modes are the 3 expected", list(cfg["modes"]) == MODES)
    add("depth nodes h0..h6,out", list(cfg["depth_nodes"]) == NODES)
    add("horizon 12, context frame 0", cfg["horizon"] == 12 and cfg["context_frame"] == 0)
    add("probe seeds explicit (5) and seed explicit", len(cfg["probe"]["seeds"]) == 5 and cfg.get("seed") is not None)
    add("feature z_only 384 patch_mean", cfg["feature"]["part"] == "z_only" and cfg["feature"]["dims"] == 384 and cfg["feature"]["pool"] == "patch_mean")
    add("probe kind linear_pooled", cfg["probe"]["kind"] == "linear_pooled")
    add("002 num_hist 1, frameskip 5", cfg2["train"]["num_hist"] == 1 and cfg2["data_impl"]["frameskip"] == 5)
    add("random_init control off, proprio_reset on", cfg["controls"]["random_init_predictor"] is False and cfg["controls"]["proprio_reset"] is True)
    add("checks tolerances as fixed", cfg["checks"] == {"out_vs_predict_rel_tol": 0.001, "step_boundary_rel_tol": 0.001, "step1_ol_eq_tf_abs_tol": 1.0e-6, "reproduce_006_r2_abs_tol": 0.005})
    add("spatial maps: node out, levels a026/ind/a248, ranks 0,1, seed 0", cfg["spatial_maps"]["node"] == "out" and cfg["spatial_maps"]["levels"] == ["a026", "ind", "a248"]
        and cfg["spatial_maps"]["episodes_rank_in_level"] == [0, 1] and cfg["spatial_maps"]["train_seed"] == 0)
    add("approved.gpu_smoke true; main needs gpu_main (not checked here)", cfg["approved"]["gpu_smoke"] is True)
    return out


def attempts_check(cfg, paths, key):
    p = Path(paths["out"]) / "attempts.json"
    d = read_json(p) if p.exists() else {}
    n = int(d.get(key, 0))
    mx = int(cfg["run"]["max_attempts"])
    if n >= mx:
        raise RuntimeError("stage key %s already failed %d times (max %d, CLAUDE.md). Stop and report the cause." % (key, n, mx))


def attempts_record(paths, key, ok):
    p = Path(paths["out"]) / "attempts.json"
    d = read_json(p) if p.exists() else {}
    d[key] = 0 if ok else int(d.get(key, 0)) + 1
    write_json(d, p)


class CheckFailed(RuntimeError):
    """One of the four pre-measurement checks failed: no result may be written."""
