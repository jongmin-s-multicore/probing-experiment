"""Runner of experiments 032, 035, 036, 037 (LeHami U1 / U2 on Push-T): train, evaluate, rollout_long, plan, efficiency.

    python experiments/0NN_.../run.py --selftest | --check | --smoke --gpu 0 | --gpu 0   (see the folder's run.py)

Units (each in its own process; files under ``<output_dir>/pusht/``):

* per training seed ``s<seed>/``: ``train`` (``train.json``, ``train/best.pt``), ``evaluate`` (``evaluate.json``) -- both by
  ``lehami.experiment`` (the 024 code path), ``rollout_long`` (``rollout_long.json``), ``plan`` per arm
  (``plan_<arm>.json``), ``efficiency`` per arm of ``efficiency.arms`` (``efficiency_<arm>.json``);
* once: ``wallclock_select`` (``wallclock_select.json``, seed ``seeds[0]``'s model: the largest S whose planning time does
  not exceed the DINO-WM reference; success is not used).

A unit whose dependency file is missing is recorded as ``waiting`` and the run ends with exit code 2 after running the
others; a finished unit is skipped on the next run (``--force`` redoes it), so the same command resumes. Exit code 1: a
unit or the upload failed. ``results.json`` (``results_smoke.json`` with ``--smoke``) is rewritten after every unit; it
is not written while nothing has run. The verdict of a smoke run is ``not_evaluable``.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("train", "evaluate", "rollout_long", "plan", "efficiency")
Unit = Tuple[str, Optional[int], Optional[str]]  # stage, seed, arm ('wallclock_select' has seed None)


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--gpu", type=int, default=None, help="sets CUDA_VISIBLE_DEVICES before torch is imported")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_upload", action="store_true")
    p.add_argument("--fetch-deps", action="store_true")
    p.add_argument("--unit", nargs=3, default=None, metavar=("STAGE", "SEED", "ARM"), help="internal: '-' for none")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------------ paths and units


def paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    plan = cfg["datasets"]["pusht"]["plan"]
    out = Path(cfg["output_dir"])
    wall = (plan["arms"].get("wallclock") or {})
    tuned = (plan["arms"].get("tuned") or {}).get("planner_file")
    ref_dir = REPO_ROOT / Path((cfg.get("depends_on") or {}).get("dinowm", "x/results.json")).parent
    tref = wall.get("time_reference") or {}
    return {
        "out": out, "dir": out / "pusht", "pairs": REPO_ROOT / plan["pairs_file"],
        "tuned": REPO_ROOT / tuned if tuned else None,
        "timing_pairs": REPO_ROOT / wall["timing_pairs"]["pairs_file"] if (wall.get("timing_pairs") or {}).get("pairs_file") else None,
        "time_reference": (ref_dir / "pusht" / f"efficiency_{tref['model']}_{tref['arm']}.json") if tref else None,
        "wallclock_select": out / "pusht" / "wallclock_select.json",
    }


def unit_file(cfg, unit: Unit) -> Path:
    stage, seed, arm = unit
    d = paths(cfg)["dir"]
    if stage == "wallclock_select":
        return d / "wallclock_select.json"
    sd = d / f"s{seed}"
    return {"train": sd / "train.json", "evaluate": sd / "evaluate.json", "rollout_long": sd / "rollout_long.json",
            "plan": sd / f"plan_{arm}.json", "efficiency": sd / f"efficiency_{arm}.json"}[stage]


def skipped_arms(cfg) -> Dict[str, str]:
    """Plan arms switched off by ``skip_arms: {arm: reason}`` in the config (user decision 2026-12-06: ``wallclock``)."""
    return dict(cfg.get("skip_arms") or {})


def skipped_report(cfg) -> Dict[str, Any]:
    """results.json entry for skipped arms; an existing ``wallclock_select.json`` is reported as information only."""
    out: Dict[str, Any] = {}
    for arm, reason in skipped_arms(cfg).items():
        node: Dict[str, Any] = {"status": "skipped by user decision", "reason": reason}
        if arm == "wallclock":
            f = unit_file(cfg, ("wallclock_select", None, None))
            if f.is_file():
                from .pusht_protocol import read_json

                node["wallclock_select_info_only"] = read_json(f)
        out[arm] = node
    return out


def all_units(cfg, stages: List[str]) -> List[Unit]:
    skip = skipped_arms(cfg)
    plan_arms = [a for a in cfg["datasets"]["pusht"]["plan"]["arms"] if a not in skip]
    units: List[Unit] = []
    for seed in cfg["seeds"]:
        for stage in ("train", "evaluate", "rollout_long"):
            if stage in stages:
                units.append((stage, seed, None))
        if "plan" in stages:
            units += [("plan", seed, a) for a in plan_arms if a != "wallclock"]
        if "efficiency" in stages:
            units += [("efficiency", seed, a) for a in cfg["efficiency"]["arms"]]
    if "plan" in stages and "wallclock" in plan_arms:
        units.append(("wallclock_select", None, None))
        units += [("plan", seed, "wallclock") for seed in cfg["seeds"]]
    return units


def missing_for(cfg, unit: Unit) -> List[str]:
    """Dependency files a unit waits for (``waiting``, exit code 2). Empty: it can run, or it follows a unit of this run."""
    p = paths(cfg)
    stage, seed, arm = unit
    miss: List[str] = []

    def need(path, label):
        if path is None or not Path(path).is_file():
            miss.append(f"{label}: {path}")

    if stage in ("plan", "efficiency"):
        need(p["pairs"], "pairs file (028 pairs stage)")
    if stage in ("plan", "efficiency") and arm in ("tuned", "wallclock"):
        need(p["tuned"], "031 selected_planner.json")
    if stage == "plan" and arm == "wallclock":
        need(p["wallclock_select"], "wallclock_select.json (unit of this run)")
    if stage == "wallclock_select":
        need(p["tuned"], "031 selected_planner.json")
        need(p["timing_pairs"], "timing pairs file (028 search_pairs.pkl)")
        need(p["time_reference"], "DINO-WM efficiency result (028)")
    return miss


# ------------------------------------------------------------------------------------------------ checks


def check(cfg, args) -> int:
    from .benchmarks import make_benchmark
    from .experiment import check_upload
    from .pusht_protocol import setting_planner

    problems: List[str] = []
    stages = list(args.stages or cfg["stages"])
    spec = cfg["datasets"]["pusht"]
    bench = make_benchmark(spec, cfg["seeds"][0], cfg["thread0_dir"])
    try:
        problems += [f"pusht: {x}" for x in bench.check(["train", "plan"] if "train" in stages else ["plan"])
                     if "pair file" not in x]
    except Exception as error:  # noqa: BLE001
        problems.append(f"pusht: {error}")
    plan = spec["plan"]
    budget, every = int(plan["budget"]["env_actions"]), int(plan["success_check"]["every_actions"])
    if budget % every:
        problems.append(f"budget {budget} is not a multiple of the success-check interval {every}")
    try:
        from .pusht_protocol import default_setting

        setting_planner(default_setting(plan), plan)
    except (ValueError, KeyError) as error:
        problems.append(f"default arm: {error}")
    if not plan.get("pairs_file"):
        problems.append("datasets.pusht.plan.pairs_file is not set (the evaluation pairs are 028's file)")
    for arm in cfg["efficiency"]["arms"]:
        if arm not in plan["arms"]:
            problems.append(f"efficiency arm {arm!r} is not a plan arm")
    if not args.no_upload:
        problems += check_upload(cfg.get("drive") or {})
    waiting = {"/".join(str(x) for x in u if x is not None): m for u in all_units(cfg, stages)
               if (m := missing_for(cfg, u))}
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
    """rclone copyto of the dependency files named in ``fetch:`` that are missing locally (reads Drive, writes local only)."""
    p = paths(cfg)
    mapping = {"pairs": p["pairs"], "tuned_planner": p["tuned"], "timing_pairs": p["timing_pairs"],
               "time_reference": p["time_reference"]}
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


def _backend(bench):
    if hasattr(bench, "plan_arm"):
        return bench
    from .pusht_eval import Thread0Arms

    return Thread0Arms(bench)


def _move_aside(path: Path) -> None:
    """Thread0 appends to its logs: a directory left by an interrupted attempt is renamed, never deleted."""
    if path.exists():
        path.rename(path.with_name(f"{path.name}.interrupted_{datetime.datetime.now():%Y%m%d_%H%M%S}"))


def run_unit(cfg, smoke: bool, unit: List[str]) -> int:
    from .benchmarks import file_sha256, make_benchmark
    from .evaluate import find_non_finite
    from .pusht_protocol import (planner_setting, resolve_arm, write_json_atomic)
    from .train import resolve_device, set_seed as seed_everything

    from . import planning_precision

    stage = unit[0]
    precision = planning_precision.apply(cfg, stage in ("plan", "efficiency", "wallclock_select"))  # before any model is built
    from . import action_record

    action_record.begin(cfg)  # off unless config record_actions / LEHAMI_RECORD_ACTIONS=1
    seed = None if unit[1] == "-" else int(unit[1])
    arm = None if unit[2] == "-" else unit[2]
    p = paths(cfg)
    out_file = unit_file(cfg, (stage, seed, arm))
    spec = cfg["datasets"]["pusht"]
    plan_spec = spec["plan"]
    model_seed = cfg["seeds"][0] if seed is None else seed
    device = resolve_device(cfg.get("device", "auto"))
    alpha = float(((plan_spec.get("lehami_overrides") or {}).get("objective") or {}).get("alpha", 0))
    overrides = plan_spec["overrides"]
    start = time.time()
    seed_everything(model_seed)
    bench = make_benchmark(spec, model_seed, cfg["thread0_dir"])
    backend = _backend(bench)
    ckpt = p["dir"] / f"s{model_seed}" / "train" / "best.pt"
    model = bench.load_model(ckpt, device)  # the EMA weights when the checkpoint says use_for_eval
    provenance = {"model_seed": model_seed, "checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt),
                  "weights_used": getattr(model, "weights_used", None), "model_config": model.config}
    if stage == "rollout_long":
        result = backend.rollout_long(model, cfg["rollout_long"], device)
    elif stage == "plan":
        planner, setting = resolve_arm(arm, plan_spec, REPO_ROOT, p["wallclock_select"])
        out_dir = p["dir"] / f"s{model_seed}" / f"plan_{arm}"
        _move_aside(out_dir)
        result = backend.plan_arm(model, planner, p["pairs"], out_dir, device, alpha, int(overrides["seed"]),
                                  int(overrides["n_evals"]))
        result.update(arm=arm, setting=setting, planner_applied=planner_setting(planner))
    elif stage == "efficiency":
        planner, setting = resolve_arm(arm, plan_spec, REPO_ROOT, p["wallclock_select"])
        result = backend.efficiency(model, planner, p["pairs"], cfg["efficiency"], device, alpha,
                                    int(overrides["seed"]), pair_index=0)
        result.update(arm=arm, setting=setting, pairs_file=str(p["pairs"]), pairs_sha256=file_sha256(p["pairs"]))
    elif stage == "wallclock_select":
        from .dinowm_eval import gpu_info
        from .pusht_eval import select_wallclock
        from .pusht_protocol import read_json, read_selected, setting_planner, wallclock_samples

        wall = plan_spec["arms"]["wallclock"]
        tuned = read_selected(REPO_ROOT / plan_spec["arms"][wall.get("base_arm", "tuned")]["planner_file"], plan_spec)
        reference = read_json(p["time_reference"])
        if reference is None or "total_ms_per_action_median" not in reference:
            raise FileNotFoundError(f"{p['time_reference']} is missing or has no total_ms_per_action_median")

        def planner_for_s(s: int) -> Dict[str, Any]:
            return setting_planner(dict(tuned, **wallclock_samples(s)), plan_spec)

        result = select_wallclock(backend, model, planner_for_s, list(wall["num_samples_grid"]), cfg["efficiency"],
                                  p["timing_pairs"], int(wall["timing_pairs"]["n"]), alpha,
                                  int(overrides["seed"]), device, float(reference["total_ms_per_action_median"]))
        here = gpu_info()
        result.update(reference_file=str(p["time_reference"]), reference_sha256=file_sha256(p["time_reference"]),
                      reference_gpu=reference.get("gpu"), this_gpu=here, same_gpu_name=bool(
                          here.get("name") and (reference.get("gpu") or {}).get("name") == here.get("name")),
                      timing_pairs_file=str(p["timing_pairs"]), timing_pairs_sha256=file_sha256(p["timing_pairs"]),
                      tuned_setting=tuned)
    else:
        raise ValueError(f"unit {unit} is not run by this runner")
    result.update(provenance)
    if precision:
        result.update(precision)
    result.update(stage_seconds=time.time() - start, smoke=smoke, unit=[stage, seed, arm],
                  finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    result["non_finite_keys"] = find_non_finite(result)
    write_json_atomic(out_file, result)
    action_record.flush(out_file)
    return 0


# ------------------------------------------------------------------------------------------------ results


def _gamma(cfg, seed: int) -> Optional[float]:
    """The learned damping coefficient (036): sigmoid(raw_gamma) of the checkpoint, EMA weights when they are the
    evaluated ones."""
    try:
        import torch

        ckpt = torch.load(paths(cfg)["dir"] / f"s{seed}" / "train" / "best.pt", map_location="cpu", weights_only=True)
        state = ckpt["ema_state"] if (ckpt.get("ema") or {}).get("use_for_eval") else ckpt["model_state"]
        values = [torch.sigmoid(v.float()).item() for k, v in state.items() if k.endswith("raw_gamma")]
        return values[0] if values else None
    except Exception:  # noqa: BLE001
        return None


def collect(cfg, smoke: bool, errors: Dict[str, Any], waiting: Dict[str, List[str]]) -> Dict[str, Any]:
    from .pusht_protocol import judge_criterion, read_json, seed_stats

    units: Dict[str, Any] = {}
    for u in all_units(cfg, list(STAGES)):
        stage, seed, arm = u
        key = "/".join(str(x) for x in u if x is not None)
        f = unit_file(cfg, u)
        if key in errors:
            units[key] = errors[key]
        elif f.is_file():
            units[key] = read_json(f) or {"error": f"{f} is not readable"}
        elif key in waiting:
            units[key] = {"status": "waiting", "missing": waiting[key]}
    rep = cfg.get("report") or {}
    summary: Dict[str, Any] = {"plan": {}, "training": {}, "gamma_by_seed": {}}
    own: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in cfg["datasets"]["pusht"]["plan"]["arms"]:
        per_seed = {}
        for seed in cfg["seeds"]:
            node = units.get(f"plan/{seed}/{arm}") or {}
            if isinstance((node.get("episodes") or {}).get("success"), list):
                per_seed[str(seed)] = float(np.mean(node["episodes"]["success"]))
                own.setdefault(arm, {})[str(seed)] = {"success": node["episodes"]["success"], "protocol": node.get("protocol"),
                                                      "pairs_sha256": node.get("pairs_sha256"), "smoke": bool(node.get("smoke"))}
        if per_seed:
            summary["plan"][arm] = seed_stats(per_seed, int(rep.get("std_ddof", 1)))
    for seed in cfg["seeds"]:
        t = units.get(f"train/{seed}") or {}
        if "epochs" in t:
            summary["training"][str(seed)] = {
                "optimizer_steps": t["epochs"] * t["steps_per_epoch"], "epochs": t["epochs"],
                "batch_size": cfg["train"]["batch_size"], "frames_per_sample": cfg["model"].get("history", 2) + cfg["train"]["rollout_horizon"],
                "train_seconds": t.get("train_seconds"), "stage_seconds": t.get("stage_seconds"),
                "trainable_parameters": t.get("trainable_parameters"), "amp": t.get("amp"), "ema": t.get("ema")}
        if (cfg.get("report_only") or {}).get("gamma") == "learned":
            summary["gamma_by_seed"][str(seed)] = _gamma(cfg, seed)
    if not summary["gamma_by_seed"]:
        summary.pop("gamma_by_seed")
    verdict = {name: judge_criterion(name, crit, own, cfg.get("reference") or {}, cfg["seeds"], REPO_ROOT, smoke,
                                     rep.get("paired_bootstrap"))
               for name, crit in (cfg.get("criteria") or {}).items()}
    report_only = {}
    for name, ref in (cfg.get("report_only") or {}).items():
        if not isinstance(ref, dict) or "dir" not in ref:
            continue
        from .pusht_protocol import read_reference

        node = {}
        for arm in ("default", "tuned"):
            entries, missing = read_reference(ref, arm, cfg["seeds"], REPO_ROOT)
            if entries:
                node[arm] = {"per_seed_mean": {k: float(np.mean(v["success"])) for k, v in entries.items()},
                             "pairs_sha256": sorted({str(v["pairs_sha256"]) for v in entries.values()}),
                             "sources": {k: v["source"] for k, v in entries.items()}}
        report_only[name] = node or {"status": "missing"}
    return {"units": units, "summary": summary, "verdict": verdict, "report_only": report_only,
            "skipped_arms": skipped_report(cfg)}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .experiment import load_config, provenance, upload, write_json

    config_path = Path(args.config).resolve()
    cfg, _ = load_config(config_path, args.smoke)
    if args.unit:
        return run_unit(cfg, args.smoke, args.unit)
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
    out_dir = p["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    errors: Dict[str, Any] = {}
    waiting: Dict[str, List[str]] = {}
    ran = 0
    timings: Dict[str, float] = {}
    t_start = time.time()
    prov = provenance(cfg, config_path, args.smoke)
    results_name = "results_smoke.json" if args.smoke else "results.json"
    pair_files = {}

    def save(final: bool = False) -> None:
        body = collect(cfg, args.smoke, errors, waiting)
        if not [k for k, v in body["units"].items() if v.get("status") != "waiting"]:
            return  # nothing ran: waiting statuses alone are not a result
        if p["pairs"].is_file() and "pairs" not in pair_files:
            from .pusht_protocol import pairs_info, pairs_overlap

            pair_files["pairs"] = pairs_info(p["pairs"])
            if p["timing_pairs"] is not None and p["timing_pairs"].is_file():
                pair_files["timing_pairs"] = pairs_info(p["timing_pairs"])
                pair_files["overlap_timing_vs_eval"] = pairs_overlap(p["timing_pairs"], p["pairs"])
        data = {"name": cfg["name"], "seeds": cfg["seeds"], "provenance": prov, "approved": cfg.get("approved"),
                "pair_files": pair_files, "timings_seconds": timings, **body, "failed_units": list(errors),
                "waiting_units": list(waiting)}
        if final:
            prov["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            data["wall_seconds"] = time.time() - t_start
        write_json(out_dir / results_name, data)

    base_cmd = [sys.executable, "-u", "-m"]
    for unit in all_units(cfg, stages):
        stage, seed, arm = unit
        key = "/".join(str(x) for x in unit if x is not None)
        f = unit_file(cfg, unit)
        if args.force and f.is_file():
            f.rename(f.with_name(f.name + f".replaced_{datetime.datetime.now():%Y%m%d_%H%M%S}"))
        if f.is_file():
            log(f"{key}: already done, skipped")
            continue
        if stage != "train" and seed is not None and not unit_file(cfg, ("train", seed, None)).is_file():
            if f"train/{seed}" in errors:
                errors[key] = {"error": f"not run: train/{seed} failed"}
                log(f"{key}: NOT RUN (train failed)")
                continue
            if "train" not in stages:
                waiting[key] = [f"train.json of seed {seed} (train stage not done)"]
                log(f"{key}: WAITING for train")
                continue
        miss = missing_for(cfg, unit)
        if stage == "plan" and arm == "wallclock" and "wallclock_select" in errors:
            errors[key] = {"error": "not run: wallclock_select failed"}
            continue
        if miss:
            waiting[key] = miss
            log(f"{key}: WAITING for {miss}")
            continue
        if stage in ("train", "evaluate"):
            cmd = base_cmd + ["lehami.experiment", "--config", str(config_path), "--unit", "pusht", str(seed), stage]
        else:
            cmd = base_cmd + ["lehami.pusht_runner", "--config", str(config_path), "--unit", stage,
                              "-" if seed is None else str(seed), arm or "-"]
        cmd += ["--smoke"] if args.smoke else []
        log(f"{key}: started")
        t0 = time.time()
        log_path = out_dir / "logs" / f"{key.replace('/', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail: List[str] = []
        with log_path.open("w") as handle:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    errors="replace")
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
