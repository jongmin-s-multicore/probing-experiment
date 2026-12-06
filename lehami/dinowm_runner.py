"""Runner of experiment 028 (DINO-WM on Push-T): stages ``train``, ``rollout_long``, ``plan``, ``efficiency``.

    python experiments/028_b1_dinowm_pusht/run.py --check | --smoke | --selftest | (full: needs approved: true)

Units (each in its own process, output ``<output_dir>/pusht/<unit>.json``, log in ``<output_dir>/logs/``):

* ``pairs``                      the evaluation pairs (and the search pairs) with thread0's own sampling, only when the
                                 file does not exist; never regenerated (``lehami/dinowm_eval.py::stage_pairs``)
* ``train``                      the vision-only DINO-WM (``lehami/dinowm_train.py``)
* ``rollout_long <model>``       models ``vision_only`` and ``proprio_released``
* ``plan <model> <arm>``         arms ``default`` / ``tuned``; every arm of both models is run here. Option
                                 ``--reuse-024-baseline`` (off) reads ``proprio_released`` / ``default`` from a 024
                                 ``baseline.json`` instead (verified)
* ``efficiency <model> <arm>``

A unit whose dependency file is missing is recorded as ``waiting`` and the run ends with exit code 2 (after running
the others). Exit code 1: a unit failed or the upload failed. A finished unit is skipped on the next run (``--force``
redoes it), so the same command resumes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("pairs", "train", "rollout_long", "plan", "efficiency")
MODELS = ("vision_only", "proprio_released")
Unit = Tuple[str, Optional[str], Optional[str]]  # stage, model, arm


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--gpu", type=int, default=None, help="sets CUDA_VISIBLE_DEVICES before torch is imported")
    p.add_argument("--gpus", default=None, help="e.g. 1,2: CUDA_VISIBLE_DEVICES, and dinowm.train.num_gpus = the number of devices "
                   "(data-parallel training through accelerate launch; the other stages use the first device)")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_upload", action="store_true")
    p.add_argument("--fetch-deps", action="store_true", help="rclone-copy missing dependency files from Drive (config fetch:)")
    p.add_argument("--reuse-024-baseline", action="store_true",
                   help="read proprio_released/default from depends_on.baseline_024 (verified) instead of running it (default: run it)")
    p.add_argument("--unit", nargs=3, default=None, metavar=("STAGE", "MODEL", "ARM"), help="internal: '-' for none")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------------ paths and deps


def _expand(text: str) -> str:
    out = os.path.expandvars(text)
    if "$" in out:
        raise KeyError(f"environment variable in {text!r} is not set (source thread0/repro/env.sh)")
    return out


def paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    spec = cfg["datasets"]["pusht"]
    out_dir = Path(cfg["output_dir"])
    p = {
        "out": out_dir, "dir": out_dir / "pusht",
        "pairs": REPO_ROOT / spec["plan"]["pairs_file"],
        "baseline_024": REPO_ROOT / (cfg["depends_on"]["baseline_024"]),
        "train_run": out_dir / "pusht" / "train_run",
    }
    arm = (spec["plan"]["arms"].get("tuned") or {}).get("planner_file")
    p["tuned"] = REPO_ROOT / arm if arm else None
    search = (cfg.get("pairs") or {}).get("search") or {}
    p["pairs_search"] = REPO_ROOT / search["file"] if search.get("file") else None
    released = cfg["models"]["proprio_released"]
    try:
        base = Path(_expand(released["ckpt_base_path"]))
        run = base / "outputs" / released["model_name"]
        p["released_yaml"] = run / "hydra.yaml"
        p["released_ckpt"] = run / "checkpoints" / f"model_{released.get('model_epoch', 'latest')}.pth"
        p["released_base"] = base
    except KeyError:
        p["released_yaml"] = p["released_ckpt"] = p["released_base"] = None
    return p


def unit_file(cfg, unit: Unit) -> Path:
    stage, model, arm = unit
    d = paths(cfg)["dir"]
    return d / (f"{stage}.json" if model is None else f"{stage}_{model}.json" if arm is None else f"{stage}_{model}_{arm}.json")


def reuse_024(cfg, flag: bool) -> bool:
    """Whether proprio_released / default is read from 024's baseline.json (off by default)."""
    return bool(flag or "default" in (cfg["models"]["proprio_released"].get("arms_from_024") or []))


def all_units(cfg, stages: List[str], reuse: bool = False) -> List[Unit]:
    arms = list(cfg["datasets"]["pusht"]["plan"]["arms"])
    units: List[Unit] = []
    if "pairs" in stages:
        units.append(("pairs", None, None))
    if "train" in stages:
        units.append(("train", None, None))
    if "rollout_long" in stages:
        units += [("rollout_long", m, None) for m in MODELS]
    if "plan" in stages:
        units += [("plan", m, a) for m in MODELS for a in arms]
    if "efficiency" in stages:
        units += [("efficiency", m, a) for m in MODELS for a in cfg["efficiency"]["arms"]]
    return units


def missing_for(cfg, unit: Unit, reuse: bool = False, stages: Optional[List[str]] = None) -> List[str]:
    """Dependency files that a unit waits for (``waiting``, exit code 2). Empty: can run (or depends on a unit of this run)."""
    p = paths(cfg)
    stage, model, arm = unit
    miss: List[str] = []

    def need(path, label):
        if path is None or not Path(path).is_file():
            miss.append(f"{label}: {path}")

    if stage == "train":
        need(p["released_yaml"], "released hydra.yaml ($DINO_CKPT)")
    if model == "proprio_released" and not (stage == "plan" and arm == "default" and reuse):
        need(p["released_yaml"], "released hydra.yaml ($DINO_CKPT)")
        need(p["released_ckpt"], "released checkpoint ($DINO_CKPT)")
    if stage in ("plan", "efficiency"):
        generated = stages is not None and "pairs" in stages and (cfg.get("pairs") or {}).get("generate", True)
        if not generated:  # otherwise the pairs stage of this run makes it
            need(p["pairs"], "pairs file (plan_pairs.pkl; the pairs stage generates it)")
    if stage == "plan" and model == "proprio_released" and arm == "default" and reuse:
        need(p["baseline_024"], "024 baseline.json (--reuse-024-baseline)")
    if arm == "tuned":
        need(p["tuned"], "031 selected_planner.json")
    return miss


# ------------------------------------------------------------------------------------------------ checks


def check(cfg, args) -> int:
    from .benchmarks import Thread0Benchmark
    from .experiment import check_upload

    problems: List[str] = []
    spec = cfg["datasets"]["pusht"]
    bench = Thread0Benchmark(spec, cfg["seeds"][0], cfg["thread0_dir"])
    stages = args.stages or cfg["stages"]
    try:
        problems += [f"pusht: {x}" for x in bench.check(["train", "plan"] if "train" in stages else ["plan"])
                     if "pair file" not in x and "baseline file" not in x]
    except Exception as error:  # noqa: BLE001
        problems.append(f"pusht: {error}")
    import importlib.util

    extra = [m for m in ("accelerate", "wandb", "tqdm", "submitit", "pymunk") if importlib.util.find_spec(m) is None]
    if extra:
        problems.append(f"packages not importable: {', '.join(extra)} (source thread0/repro/env.sh)")
    plan = spec["plan"]
    budget, every = int(plan["budget"]["env_actions"]), int(plan["success_check"]["every_actions"])
    for name, arm in plan["arms"].items():
        if "planner" in arm:
            k = int(arm["planner"]["n_taken_actions"])
            if budget % k:
                problems.append(f"arm {name}: n_taken_actions {k} does not divide the budget {budget}")
            elif "max_iter" in arm["planner"] and int(arm["planner"]["max_iter"]) != budget // k:
                problems.append(f"arm {name}: max_iter {arm['planner']['max_iter']} != budget {budget} / k {k}")
    from .dinowm_train import check_batch_split, train_options

    try:
        opts = train_options(cfg["dinowm"]["train"])
        if opts["num_gpus"] > 1:
            released = paths(cfg)["released_yaml"]
            if released.is_file():  # batch size of the run: smoke override, else the released config
                from omegaconf import OmegaConf

                batch = cfg["dinowm"]["train"].get("batch_size") if args.smoke else None
                batch = batch or int(OmegaConf.load(released).training.batch_size)
                check_batch_split(batch, opts["num_gpus"])
            else:
                log(f"note: batch size / num_gpus {opts['num_gpus']} divisibility is checked when {released} exists")
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() < opts["num_gpus"]:
                problems.append(f"num_gpus {opts['num_gpus']} but {torch.cuda.device_count()} visible CUDA devices")
        if opts["feature_cache"].get("enabled") and not opts["feature_cache"].get("dir"):
            problems.append("feature_cache.enabled without feature_cache.dir")
    except ValueError as error:
        problems.append(str(error))
    if not args.no_upload:
        problems += check_upload(cfg.get("drive") or {})
    waiting: Dict[str, List[str]] = {}
    reuse = reuse_024(cfg, args.reuse_024_baseline)
    for unit in all_units(cfg, list(stages), reuse):
        miss = missing_for(cfg, unit, reuse, list(stages))
        if miss:
            waiting["/".join(x for x in unit if x)] = miss
    for pr in problems:
        log(f"PROBLEM {pr}")
    for unit, miss in waiting.items():
        log(f"WAITING {unit}: {'; '.join(miss)}")
    if problems:
        return 1
    log(f"check: {'dependencies missing for ' + str(len(waiting)) + ' units' if waiting else 'all dependency files present'}; "
        f"approved={cfg.get('approved')}; upload to {(cfg.get('drive') or {}).get('remote')}")
    return 2 if waiting else 0


def fetch_deps(cfg) -> int:
    """rclone copy of the dependency files named in ``fetch:`` that are missing locally (reads Drive, writes local only)."""
    p = paths(cfg)
    mapping = {"pairs": p["pairs"], "baseline_024": p["baseline_024"], "tuned_planner": p["tuned"]}
    code = 0
    for key, remote in (cfg.get("fetch") or {}).items():
        local = mapping.get(key)
        if local is None or local.is_file():
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(["rclone", "copyto", remote, str(local)], capture_output=True, text=True)
        log(f"fetch {key}: {remote} -> {local}: {'ok' if done.returncode == 0 else 'FAILED ' + done.stderr[-300:]}")
        code |= done.returncode != 0
    return int(code)


# ------------------------------------------------------------------------------------------------ units


def _model_source(cfg, model: str, train_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    p = paths(cfg)
    if model == "vision_only":
        if train_json is None:
            raise FileNotFoundError("train.json: the train stage is not done")
        epoch = cfg["dinowm"]["train"].get("eval_checkpoint", "latest")
        return {"ckpt_base_path": train_json["ckpt_base_path"], "model_name": train_json["model_name"],
                "model_epoch": epoch, "alpha": float(cfg["models"]["vision_only"]["objective"]["alpha"])}
    rel = cfg["models"]["proprio_released"]
    return {"ckpt_base_path": str(p["released_base"]), "model_name": rel["model_name"],
            "model_epoch": rel.get("model_epoch", "latest"), "alpha": float(rel["objective"]["alpha"])}


def verify_reuse(baseline: Dict[str, Any], cfg) -> Dict[str, Any]:
    """Compares 024's baseline.json with what this experiment would run for proprio_released / default."""
    plan = cfg["datasets"]["pusht"]["plan"]
    arm = plan["arms"]["default"]["planner"]
    sub = arm["sub_planner"]
    o = plan["overrides"]
    proto = baseline.get("protocol") or {}
    ckpt = baseline.get("checkpoint") or {}
    checks = {
        "n_evals": proto.get("n_evals") == o["n_evals"],
        "seed": proto.get("seed") == o["seed"],
        "goal_H": proto.get("goal_H") == o["goal_H"],
        "goal_source_dset_when_sampled": proto.get("goal_source") == o["goal_source"],
        "alpha": (proto.get("objective") or {}).get("alpha") == cfg["models"]["proprio_released"]["objective"]["alpha"],
        "max_iter": (proto.get("planner") or {}).get("max_iter") == int(plan["budget"]["env_actions"]) // int(arm["n_taken_actions"]),
        "n_taken_actions": (proto.get("planner") or {}).get("n_taken_actions") == arm["n_taken_actions"],
        "sub_planner": all(((proto.get("planner") or {}).get("sub_planner") or {}).get(k) == sub[k]
                           for k in ("horizon", "num_samples", "topk", "opt_steps")),
        "model_name": ckpt.get("model_name") == cfg["models"]["proprio_released"]["model_name"],
        "model_epoch": ckpt.get("model_epoch") == cfg["models"]["proprio_released"].get("model_epoch", "latest"),
        "has_success_list": len((baseline.get("episodes") or {}).get("success", [])) == o["n_evals"],
    }
    return {"checks": checks, "passed": all(checks.values()),
            "not_verifiable": ["baseline.json does not record the hash of the pairs file it planned on "
                               "(024's baseline stage reads <outputs>/pusht/plan_pairs.pkl; this experiment records the "
                               "hash of the pairs file it is configured with next to it)",
                               "whether the same planning code revision was used on the pod"]}


def _selected_setting_id(path: Path) -> Optional[str]:
    data = json.loads(Path(path).read_text())
    for node in (data, data.get("planner"), data.get("selected")):
        if isinstance(node, dict) and node.get("setting_id") is not None:
            return str(node["setting_id"])
    return None


def tuned_copy_decision(cfg, stage: str, model: str, arm: str, smoke: bool) -> Dict[str, Any]:
    """``tuned_copy_if_identical`` (user approval 2026-12-06): decides what the tuned unit does.

    Returns ``{"action": "run"|"copy"|"wait", "reason": ..., "source": Path, "setting_id": ...}``. Strict: anything that cannot be
    compared, or differs, is ``run`` (the old behaviour). ``wait``: identical, but the default file of the same model is not there yet."""
    if arm != "tuned" or stage not in ("plan", "efficiency") or not cfg.get("tuned_copy_if_identical"):
        return {"action": "run", "reason": "rule off or not a tuned plan/efficiency unit"}
    try:
        from . import dinowm_eval as de

        plan_spec = cfg["datasets"]["pusht"]["plan"]
        d = de.arm_planner("default", plan_spec, REPO_ROOT)
        t = de.arm_planner("tuned", plan_spec, REPO_ROOT)  # also checks the file's budget and success_check against this config
        chosen = de.read_tuned_planner(REPO_ROOT / plan_spec["arms"]["tuned"]["planner_file"], plan_spec)
        if chosen.get("warm_start") is None:
            return {"action": "run", "reason": "selected planner file has no warm_start field"}
        if json.loads(json.dumps(d, sort_keys=True, default=str)) != json.loads(json.dumps(t, sort_keys=True, default=str)):
            return {"action": "run", "reason": "resolved planner differs from the default arm"}
        # the budget / schedule are the same by construction (the same plan_spec); the objective alpha is the model's, same for both arms
        sub, k = d["sub_planner"], int(d["n_taken_actions"])
        plain = int(sub["horizon"]) == k == int(plan_spec["success_check"]["every_actions"])
        if not plain and bool(chosen["warm_start"]) != True:  # warm_start only is a no-op when horizon == k == check_every
            return {"action": "run", "reason": "warm_start differs and the planner is not the plain shape"}
        sid = _selected_setting_id(REPO_ROOT / plan_spec["arms"]["tuned"]["planner_file"])
    except Exception as error:  # noqa: BLE001
        return {"action": "run", "reason": f"cannot compare ({type(error).__name__}: {error})"}
    src = unit_file(cfg, (stage, model, "default"))
    rel = str(src.relative_to(REPO_ROOT)) if src.is_absolute() and REPO_ROOT in src.parents else str(src)
    if not src.is_file():
        return {"action": "wait", "reason": "identical; default result not there yet", "source": src, "missing": [f"default result: {src}"]}
    try:
        data = json.loads(src.read_text())
        eff = data.get("effective_setting") if stage == "plan" else data.get("planner")
        if stage == "plan":
            ok = (isinstance(data.get("episodes"), dict) and data.get("metrics") is not None and isinstance(eff, dict)
                  and all(eff.get(key) == val for key, val in (
                      ("n_taken_actions", k), ("horizon", int(sub["horizon"])), ("num_samples", int(sub["num_samples"])),
                      ("topk", int(sub["topk"])), ("opt_steps", int(sub["opt_steps"])), ("var_scale", sub["var_scale"]),
                      ("planner_class", d["_target_"]))))
        else:
            es = (eff or {}).get("sub_planner") or {}
            ok = (data.get("total_ms_per_action_median") is not None and isinstance(eff, dict)
                  and int(eff.get("n_taken_actions", -1)) == k and int(eff.get("max_iter", -1)) == int(d["max_iter"])
                  and all(es.get(key) == sub[key] for key in ("horizon", "num_samples", "topk", "opt_steps", "var_scale")))
        ok = ok and data.get("unit") == [stage, model, "default"] and bool(data.get("smoke")) == bool(smoke) and data.get("arm") == "default"
    except Exception as error:  # noqa: BLE001
        return {"action": "run", "reason": f"default file unreadable ({type(error).__name__}: {error})"}
    if not ok:
        return {"action": "run", "reason": "default file incomplete or its recorded setting differs"}
    return {"action": "copy", "source": src, "source_rel": rel, "setting_id": sid, "data": data,
            "reason": "selected setting identical to default; deterministic rerun verified on 036 s0"}


def run_unit(cfg, smoke: bool, unit: List[str], reuse: bool) -> int:
    from .benchmarks import file_sha256, jsonable
    from .evaluate import find_non_finite, null_non_finite
    from .train import resolve_device

    from . import planning_precision

    stage = unit[0]
    precision = planning_precision.apply(cfg, stage in ("plan", "efficiency"))  # before any model is built or loaded
    from . import action_record

    action_record.begin(cfg)  # off unless config record_actions / LEHAMI_RECORD_ACTIONS=1
    model = None if unit[1] == "-" else unit[1]
    arm = None if unit[2] == "-" else unit[2]
    p = paths(cfg)
    out_file = unit_file(cfg, (stage, model, arm))
    spec = cfg["datasets"]["pusht"]
    seed = cfg["seeds"][0]
    start = time.time()
    decision = tuned_copy_decision(cfg, stage, model, arm, smoke) if stage in ("plan", "efficiency") and arm == "tuned" else {"action": "run"}
    if decision["action"] == "wait":
        log(f"WAITING {unit}: {'; '.join(decision['missing'])} (tuned planner identical to default: copy, not run)")
        return 2
    if decision["action"] == "copy":
        result = dict(decision["data"])
        result.update(arm="tuned", setting_id=decision["setting_id"], copied_from=decision["source_rel"],
                      copy_reason=decision["reason"], copied_at=datetime.datetime.now().isoformat(timespec="seconds"))
        if isinstance(result.get("unit"), list):
            result["unit"] = [stage, model, "tuned"]
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(out_file)
        log(f"{unit}: tuned planner identical to default -> copied {decision['source_rel']}")
        return 0
    if decision.get("reason", "").startswith(("resolved", "cannot", "default file", "selected", "warm")):
        log(f"{unit}: tuned_copy_if_identical on but running the unit: {decision['reason']}")
    if stage == "pairs":
        from . import dinowm_eval as de
        from .benchmarks import use_thread0

        use_thread0(cfg["thread0_dir"])
        result = de.stage_pairs(de.make_bench(spec, seed, cfg["thread0_dir"]), cfg, p, REPO_ROOT)
    elif stage == "train":
        from .benchmarks import expand_env
        from .dinowm_train import stage_train

        run_dir = p["train_run"] / "outputs" / "vision_only"
        from .dinowm_train import launch_train, train_options

        n_gpus = train_options(cfg["dinowm"]["train"])["num_gpus"]
        if n_gpus > 1 and "LEHAMI_DDP_CHILD" not in os.environ:  # this process only launches the N training processes
            if p["released_yaml"].is_file():
                from omegaconf import OmegaConf
                from .dinowm_train import check_batch_split

                tb = cfg["dinowm"]["train"].get("batch_size") if smoke else None
                check_batch_split(tb or int(OmegaConf.load(p["released_yaml"]).training.batch_size), n_gpus)
            args_ = ["--config", str(cfg["_config_path"]), "--unit", "train", "-", "-"] + (["--smoke"] if smoke else []) + (
                ["--gpus", cfg["_gpus_arg"]] if cfg.get("_gpus_arg") else [])
            return launch_train(cfg, args_, n_gpus)
        result = stage_train(cfg, smoke, run_dir, p["released_yaml"], expand_env(spec["loader_kwargs"]["data_path"]), seed)
        if result is None:  # a non-main process of the data-parallel run: the main process writes train.json
            return 0
    else:
        from . import dinowm_eval as de
        from .benchmarks import use_thread0

        use_thread0(cfg["thread0_dir"])
        train_json = json.loads(unit_file(cfg, ("train", None, None)).read_text()) if unit_file(cfg, ("train", None, None)).is_file() else None
        device = resolve_device(cfg.get("device", "auto"))
        bench = de.make_bench(spec, seed, cfg["thread0_dir"])
        if stage == "plan" and model == "proprio_released" and arm == "default" and reuse:
            baseline = json.loads(p["baseline_024"].read_text())
            verification = verify_reuse(baseline, cfg)
            if not verification["passed"]:
                raise RuntimeError(f"024 baseline.json cannot be reused: {verification['checks']}")
            result = {"reused_from": str(p["baseline_024"]), "source_sha256": file_sha256(p["baseline_024"]),
                      "verification": verification, "pairs_file": spec["plan"]["pairs_file"],
                      "pairs_sha256": file_sha256(p["pairs"]),
                      **{k: baseline[k] for k in ("metrics", "episodes", "protocol", "checkpoint", "planning_timing") if k in baseline}}
        else:
            src = _model_source(cfg, model, train_json)
            wm, model_cfg = de.load_wm(src["ckpt_base_path"], src["model_name"], src["model_epoch"], device)
            num_hist = int(model_cfg.num_hist)
            if stage == "plan":
                result = de.run_plan(bench, wm, arm, src["alpha"], spec["plan"], p["pairs"],
                                     p["dir"] / f"plan_{model}_{arm}", REPO_ROOT, num_hist)
            elif stage == "efficiency":
                result = de.run_efficiency(bench, wm, arm, src["alpha"], spec["plan"], cfg["efficiency"], p["pairs"],
                                           REPO_ROOT, num_hist, int(spec["plan"]["overrides"]["seed"]))
            else:
                _, trajs = bench._load(num_hist + 1, need=("train", "valid"))
                result = de.run_rollout_long(wm, trajs, cfg["rollout_long"], spec["frameskip"], device)
            result["checkpoint"] = dict(src)
            result["model"] = model
            result["rollout_tokens_num_hist"] = num_hist
    import torch

    result.update(stage_seconds=time.time() - start, smoke=smoke, unit=[stage, model, arm],
                  gpu=_gpu(), finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    if precision:
        result.update(precision)
    result["non_finite_keys"] = find_non_finite(result)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(null_non_finite(jsonable(result)), indent=2, allow_nan=False))
    tmp.replace(out_file)
    action_record.flush(out_file)
    return 0


def _gpu() -> Dict[str, Any]:
    from .dinowm_eval import gpu_info

    return gpu_info()


# ------------------------------------------------------------------------------------------------ results


def paired_bootstrap(a: List[float], b: List[float], n: int, seed: int, level: float) -> Dict[str, Any]:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape or x.size == 0:
        return {"error": "success lists differ in length"}
    d = x - y
    rng = np.random.RandomState(seed)
    means = np.array([d[rng.randint(0, d.size, d.size)].mean() for _ in range(n)])
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)], "n_pairs": int(d.size), "n_resamples": n,
            "seed": seed, "level": level}


def collect(cfg, errors: Dict[str, Any], waiting: Dict[str, List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for unit in all_units(cfg, list(STAGES), False):
        stage, model, arm = unit
        key = "/".join(x for x in unit if x)
        f = unit_file(cfg, unit)
        node: Any = None
        if key in errors:
            node = errors[key]
        elif f.is_file():
            node = json.loads(f.read_text())
        elif key in waiting:
            node = {"status": "waiting", "missing": waiting[key]}
        if node is not None:
            out[key] = node
    plans = {k: v for k, v in out.items() if k.startswith("plan/") and "episodes" in v}
    rep = cfg.get("report") or {}
    comparisons = {}
    pb = rep.get("paired_bootstrap")
    for arm in cfg["datasets"]["pusht"]["plan"]["arms"]:
        a, b = plans.get(f"plan/vision_only/{arm}"), plans.get(f"plan/proprio_released/{arm}")
        if a and b and pb:
            comparisons[arm] = dict(paired_bootstrap(a["episodes"]["success"], b["episodes"]["success"],
                                                     pb["n_resamples"], pb["seed"], pb["level"]),
                                    definition="success(vision_only) - success(proprio_released), same pairs file")
    for key, node in out.items():  # a tuned unit that is a labelled copy of the default result stays visibly marked
        if isinstance(node, dict) and node.get("copied_from"):
            node["is_copy"] = True
            node["copy_note"] = f"copy of {node['copied_from']} ({node.get('copy_reason')})"
    return {"units": out, "comparisons_vision_only_minus_proprio_released": comparisons}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gpu is not None and args.gpus is not None:
        raise SystemExit("use --gpu or --gpus, not both")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    from .experiment import _git, load_config, provenance, upload, write_json

    config_path = Path(args.config).resolve()
    cfg, _ = load_config(config_path, args.smoke)
    if args.gpus is not None:
        cfg["dinowm"]["train"]["num_gpus"] = len([g for g in args.gpus.split(",") if g.strip() != ""])
        cfg["_gpus_arg"] = args.gpus
    cfg["_config_path"] = str(config_path)
    if args.unit:
        return run_unit(cfg, args.smoke, args.unit, reuse_024(cfg, args.reuse_024_baseline))
    if args.fetch_deps:
        return fetch_deps(cfg)
    if args.check:
        return check(cfg, args)

    stages = [s for s in STAGES if s in (args.stages or cfg["stages"])]
    code = check(cfg, args)
    if code == 1:
        return 1
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2

    p = paths(cfg)
    out_dir: Path = p["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    errors: Dict[str, Any] = {}
    waiting: Dict[str, List[str]] = {}
    ran = 0
    timings: Dict[str, float] = {}
    t_start = time.time()
    prov = provenance(cfg, config_path, args.smoke)
    results_name = "results_smoke.json" if args.smoke else "results.json"

    def save(final: bool = False) -> None:
        body = collect(cfg, errors, waiting)
        real = [k for k, v in body["units"].items() if v.get("status") != "waiting"]
        if not real:
            return  # nothing ran: no results file (waiting statuses alone are not a result)
        data = {"name": cfg["name"], "seeds": cfg["seeds"], "provenance": prov, "approved": cfg.get("approved"),
                "timings_seconds": timings, **body,
                "failed_units": list(errors), "waiting_units": list(waiting)}
        if final:
            prov["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            data["wall_seconds"] = time.time() - t_start
        write_json(out_dir / results_name, data)

    reuse = reuse_024(cfg, args.reuse_024_baseline)
    for unit in all_units(cfg, stages, reuse):
        key = "/".join(x for x in unit if x)
        f = unit_file(cfg, unit)
        if args.force and f.is_file():
            f.unlink()
        if f.is_file():
            log(f"{key}: already done, skipped")
            continue
        if unit[0] in ("plan", "efficiency") and "pairs" in errors:
            errors[key] = {"error": "not run: pairs failed"}
            log(f"{key}: NOT RUN (pairs failed)")
            continue
        if unit[0] != "train" and unit[1] == "vision_only" and not unit_file(cfg, ("train", None, None)).is_file():
            if "train" in stages and "train" in errors:
                errors[key] = {"error": "not run: train failed"}
                log(f"{key}: NOT RUN (train failed)")
                continue
            if "train" in waiting or "train" not in stages:
                waiting[key] = ["train.json (train stage not done)"]
                log(f"{key}: WAITING for train")
                continue
        miss = missing_for(cfg, unit, reuse, stages)
        if miss:
            waiting[key] = miss
            log(f"{key}: WAITING for {miss}")
            continue
        cmd = [sys.executable, "-u", "-m", "lehami.dinowm_runner", "--config", str(config_path), "--unit",
               unit[0], unit[1] or "-", unit[2] or "-"] + (["--smoke"] if args.smoke else []) + (
            ["--reuse-024-baseline"] if args.reuse_024_baseline else []) + (["--gpus", args.gpus] if args.gpus else [])
        log(f"{key}: started")
        t0 = time.time()
        log_path = out_dir / "logs" / f"{key.replace('/', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail: List[str] = []
        with log_path.open("w") as handle:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                handle.write(line)
                tail = (tail + [line])[-40:]
            rc = proc.wait()
        timings[key] = time.time() - t0
        if rc == 0 and f.is_file():
            ran += 1
            log(f"{key}: done in {timings[key]:.0f} s")
        else:
            errors[key] = {"error": f"exit code {rc}", "log": str(log_path), "log_tail": "".join(tail)}
            log(f"{key}: FAILED (exit code {rc}, log {log_path})")
        save()
    save(final=True)

    failed = list(errors)
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    if drive.get("remote") and (ran or failed):
        status = upload(out_dir, drive, cfg["name"])
        write_json(out_dir / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
        if not status["ok"]:
            failed.append("upload")
    if failed:
        log(f"FAILED: {failed}")
        return 1
    if waiting:
        log(f"WAITING: {list(waiting)} (exit code 2; run the same command again when the files exist)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
