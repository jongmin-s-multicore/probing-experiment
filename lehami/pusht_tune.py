"""Runner of experiment 031: CEM-MPC settings on 024's Push-T checkpoints (U0, no retraining).

Units (each in its own process; files under ``<output_dir>``):

* ``search <setting> <seed>``     ``search/<setting>_s<seed>.json``: the setting on the 20 search pairs (planning seed 100)
* ``efficiency <setting>``        ``efficiency/<setting>.json``: planning ms per executed action (spec 4.4), seeds[0]'s model,
                                  first search pair
* ``select``                      ``selected_planner.json`` (format below) from the search and efficiency units only
* ``evaluate_selected <seed>``    ``evaluate_selected/s<seed>.json``: the selected setting on the 50 evaluation pairs

``selected_planner.json`` (format ``031_selected_planner_v1``; read by ``pusht_protocol.read_selected`` and by
``dinowm_eval.read_tuned_planner``, which finds ``n_taken_actions`` and ``sub_planner`` at the top level)::

    {"format": ..., "setting_id": "c05", "n_taken_actions": k, "warm_start": bool,
     "sub_planner": {"horizon": H, "num_samples": S, "topk": ..., "opt_steps": ..., "var_scale": ...},
     "budget": {"env_actions": 50}, "success_check": {"every_actions": 5}, "objective": {"alpha": 0},
     "selection": {...the search table, the efficiency table, the tie-break trail...}, "provenance": {...}}

The success schedule (spec 4.2): every setting gets the same budget of ``budget.env_actions`` executed actions
(``max_iter = budget / k``) and success is tested after 5, 10, ..., 50 executed actions (``success_check``), also in the
middle of a chunk for k < 5 (``lehami.dinowm_mpc.PeriodicCheckMPCPlanner``). Warm start follows ``warm_start`` of the
setting (``lehami.pusht_mpc``). A missing dependency (checkpoint, pair file, an earlier unit) is ``waiting`` (exit code 2).
Exit code 1: a unit failed or the upload failed.
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("search", "select", "evaluate_selected", "efficiency")
TOL = 1e-9
Unit = Tuple[str, Optional[str], Optional[int]]  # stage, setting id, seed


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_upload", action="store_true")
    p.add_argument("--fetch-deps", action="store_true")
    p.add_argument("--unit", nargs=3, default=None, metavar=("STAGE", "SETTING", "SEED"), help="internal: '-' for none")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------------ config


def grid_ids(cfg: Dict[str, Any], config_path: Path, smoke: bool) -> List[str]:
    """Settings of ``grid`` in file order. With ``--smoke`` only the ones the config's ``smoke.grid`` names (the merge of
    the smoke section would otherwise keep the other settings of the full grid)."""
    if smoke:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        return [c for c in cfg["grid"] if c in ((raw.get("smoke") or {}).get("grid") or {})]
    return list(cfg["grid"])


def setting_of(cfg: Dict[str, Any], cid: str) -> Dict[str, Any]:
    g, f = cfg["grid"][cid], cfg["fixed"]
    return {"H": g["H"], "k": g["k"], "S": g["S"], "warm_start": bool(g["warm_start"]),
            "topk": max(1, int(round(float(f["topk_share"]) * g["S"]))), "opt_steps": int(f["opt_steps"]),
            "var_scale": f.get("var_scale", 1)}


def plan_spec_of(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The planning spec handed to ``pusht_protocol``: the dataset's plan block with this experiment's budget / schedule."""
    return dict(cfg["datasets"]["pusht"]["plan"], budget=cfg["budget"], success_check=cfg["success_check"])


def paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = Path(cfg["output_dir"])
    pairs = cfg["pairs"]
    ck = cfg["checkpoints"]
    return {
        "out": out, "search_pairs": REPO_ROOT / pairs["search"]["file"], "eval_pairs": REPO_ROOT / pairs["eval"]["pairs_file"],
        "ckpt": lambda seed: REPO_ROOT / ck["dir"] / ck["dataset"] / f"s{seed}" / "train" / (
            "best.pt" if ck.get("which", "best") == "best" else "last.pt"),
        "selected": out / "selected_planner.json",
    }


def unit_file(cfg, unit: Unit) -> Path:
    stage, cid, seed = unit
    out = Path(cfg["output_dir"])
    return {"search": out / "search" / f"{cid}_s{seed}.json", "efficiency": out / "efficiency" / f"{cid}.json",
            "select": out / "selected_planner.json", "evaluate_selected": out / "evaluate_selected" / f"s{seed}.json"}[stage]


def all_units(cfg, ids: List[str], stages: List[str]) -> List[Unit]:
    units: List[Unit] = []
    if "search" in stages:
        units += [("search", c, s) for c in ids for s in cfg["seeds"]]
    if "efficiency" in stages:
        units += [("efficiency", c, None) for c in ids]
    if "select" in stages:
        units.append(("select", None, None))
    if "evaluate_selected" in stages:
        units += [("evaluate_selected", None, s) for s in cfg["seeds"]]
    return units


def missing_for(cfg, ids: List[str], unit: Unit) -> List[str]:
    p = paths(cfg)
    stage, cid, seed = unit
    miss: List[str] = []

    def need(path, label):
        if not Path(path).is_file():
            miss.append(f"{label}: {path}")

    if stage in ("search", "efficiency", "evaluate_selected"):
        need(p["ckpt"](cfg["seeds"][0] if seed is None else seed), "024 checkpoint")
    if stage in ("search", "efficiency"):
        need(p["search_pairs"], "search pairs (028 pairs stage)")
    if stage == "evaluate_selected":
        need(p["eval_pairs"], "evaluation pairs (028 pairs stage)")
        need(p["selected"], "selected_planner.json (select unit of this run)")
    if stage == "select":
        for u in all_units(cfg, ids, ["search", "efficiency"]):
            if not unit_file(cfg, u).is_file():
                miss.append(f"unit file: {unit_file(cfg, u)}")
    return miss


# ------------------------------------------------------------------------------------------------ check


def stages_of(cfg, args) -> List[str]:
    """``--stages`` or the config's stages plus ``efficiency`` (the config keeps it in its own block, not in ``stages``)."""
    return list(args.stages or (list(cfg["stages"]) + ["efficiency"]))


def check(cfg, args, ids: List[str]) -> int:
    from .benchmarks import make_benchmark
    from .experiment import check_upload
    from .pusht_protocol import setting_planner

    problems: List[str] = []
    stages = stages_of(cfg, args)
    spec = cfg["datasets"]["pusht"]
    bench = make_benchmark(spec, cfg["seeds"][0], cfg["thread0_dir"])
    try:
        problems += [f"pusht: {x}" for x in bench.check(["plan"]) if "pair file" not in x]
    except Exception as error:  # noqa: BLE001
        problems.append(f"pusht: {error}")
    plan = plan_spec_of(cfg)
    budget, every = int(cfg["budget"]["env_actions"]), int(cfg["success_check"]["every_actions"])
    if budget % every:
        problems.append(f"budget {budget} is not a multiple of the success-check interval {every}")
    if not ids:
        problems.append("the grid is empty")
    for cid in ids:
        try:
            setting_planner(setting_of(cfg, cid), plan)
        except (ValueError, KeyError) as error:
            problems.append(f"grid {cid}: {error}")
    if not args.no_upload:
        problems += check_upload(cfg.get("drive") or {})
    waiting = {"/".join(str(x) for x in u if x is not None): m for u in all_units(cfg, ids, stages)
               if (m := missing_for(cfg, ids, u))
               and not (u[0] in ("select", "evaluate_selected") and all("unit of this run" in x or "unit file" in x
                                                                        or "selected_planner" in x for x in m))}
    for pr in problems:
        log(f"PROBLEM {pr}")
    for unit, miss in waiting.items():
        log(f"WAITING {unit}: {'; '.join(miss)}")
    if problems:
        return 1
    log(f"check: {'dependencies missing for ' + str(len(waiting)) + ' units' if waiting else 'all dependency files present'}; "
        f"approved={cfg.get('approved')}; grid {ids}; upload to {(cfg.get('drive') or {}).get('remote')}")
    return 2 if waiting else 0


def fetch_deps(cfg) -> int:
    p = paths(cfg)
    mapping = {"pairs_search": p["search_pairs"], "pairs": p["eval_pairs"]}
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


# ------------------------------------------------------------------------------------------------ selection


def select_setting(table: Dict[str, Dict[str, float]], ms: Dict[str, float], order: List[str]) -> Dict[str, Any]:
    """``table[setting][seed]`` = success on the search pairs, ``ms[setting]`` = planning ms per executed action,
    ``order`` = grid order. The highest mean over seeds wins; ties (within 1e-9) go to the lower ms per action, then to
    the lower grid index (spec / config ``selection.tie_break``)."""
    means = {c: float(np.mean(list(v.values()))) for c, v in table.items()}
    top = max(means.values())
    tied = [c for c in order if abs(means[c] - top) <= TOL]
    trail = {"mean_success": means, "top": top, "tied_for_top": tied}
    if len(tied) > 1:
        best_ms = min(ms[c] for c in tied)
        tied2 = [c for c in tied if abs(ms[c] - best_ms) <= TOL]
        trail.update(tie_break_ms={c: ms[c] for c in tied}, tied_after_ms=tied2)
        tied = tied2
    return {"selected": tied[0], **trail}


def run_select(cfg, ids: List[str], config_path: Path, smoke: bool) -> Dict[str, Any]:
    from .benchmarks import file_sha256
    from .experiment import _git
    from .pusht_protocol import SELECTED_FORMAT, pairs_info, pairs_overlap, read_json

    p = paths(cfg)
    table = {c: {str(s): float(np.mean(read_json(unit_file(cfg, ("search", c, s)))["episodes"]["success"]))
                 for s in cfg["seeds"]} for c in ids}
    ms = {c: float(read_json(unit_file(cfg, ("efficiency", c, None)))["total_ms_per_action_median"]) for c in ids}
    chosen = select_setting(table, ms, ids)
    cid = chosen["selected"]
    setting = setting_of(cfg, cid)
    searches = {c: {str(s): read_json(unit_file(cfg, ("search", c, s))) for s in cfg["seeds"]} for c in ids}
    sha = {r["pairs_sha256"] for c in ids for r in searches[c].values()}
    if len(sha) != 1:
        raise RuntimeError(f"search units were run on different pair files: {sorted(sha)}")
    return {
        "format": SELECTED_FORMAT, "setting_id": cid, "n_taken_actions": int(setting["k"]),
        "warm_start": bool(setting["warm_start"]),
        "sub_planner": {"horizon": int(setting["H"]), "num_samples": int(setting["S"]), "topk": int(setting["topk"]),
                        "opt_steps": int(setting["opt_steps"]), "var_scale": setting["var_scale"]},
        "budget": dict(cfg["budget"]), "success_check": dict(cfg["success_check"]), "objective": dict(cfg["objective"]),
        "selection": {"metric": cfg["selection"]["metric"], "aggregate": cfg["selection"]["aggregate"],
                      "tie_break": cfg["selection"]["tie_break"], "grid": {c: cfg["grid"][c] for c in ids},
                      "search_success_by_setting_and_seed": table, "planning_ms_per_action_by_setting": ms, **chosen,
                      "evaluation_pairs_used_for_selection": False},
        "provenance": {
            "smoke": smoke, "search_pairs": pairs_info(p["search_pairs"]), "search_runs_pairs_sha256": sorted(sha)[0],
            "eval_pairs": pairs_info(p["eval_pairs"]) if p["eval_pairs"].is_file() else None,
            "search_vs_eval_overlap": pairs_overlap(p["search_pairs"], p["eval_pairs"]) if p["eval_pairs"].is_file() else None,
            "checkpoints_sha256": {str(s): file_sha256(p["ckpt"](s)) for s in cfg["seeds"]},
            "code": _git(REPO_ROOT, REPO_ROOT / "lehami", Path(config_path).parent),
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds")},
    }


# ------------------------------------------------------------------------------------------------ units


def run_unit(cfg, config_path: Path, smoke: bool, unit: List[str]) -> int:
    from .benchmarks import file_sha256, make_benchmark
    from .evaluate import find_non_finite
    from .pusht_protocol import (planner_setting, read_json, read_selected, setting_planner, write_json_atomic)
    from .train import resolve_device, set_seed

    from . import planning_precision

    stage = unit[0]
    precision = planning_precision.apply(cfg, stage in ("search", "evaluate_selected", "efficiency"))  # before any model is loaded
    from . import action_record

    action_record.begin(cfg)  # off unless config record_actions / LEHAMI_RECORD_ACTIONS=1
    cid = None if unit[1] == "-" else unit[1]
    seed = None if unit[2] == "-" else int(unit[2])
    ids = grid_ids(cfg, config_path, smoke)
    p = paths(cfg)
    out_file = unit_file(cfg, (stage, cid, seed))
    start = time.time()
    if stage == "select":
        result = run_select(cfg, ids, config_path, smoke)
        write_json_atomic(out_file, result)
        return 0
    plan_spec = plan_spec_of(cfg)
    model_seed = cfg["seeds"][0] if seed is None else seed
    device = resolve_device(cfg.get("device", "auto"))
    alpha = float(cfg["objective"]["alpha"])
    set_seed(model_seed)
    bench = make_benchmark(cfg["datasets"]["pusht"], model_seed, cfg["thread0_dir"])
    if hasattr(bench, "plan_arm"):
        backend = bench
    else:
        from .pusht_eval import Thread0Arms

        backend = Thread0Arms(bench)
    ckpt = p["ckpt"](model_seed)
    model = bench.load_model(ckpt, device)
    if getattr(model, "weights_used", "raw") != "raw":
        raise RuntimeError("031 evaluates 024's raw weights; the checkpoint selected EMA weights")
    ps = cfg["pairs"]
    if stage == "search":
        setting = setting_of(cfg, cid)
        planner = setting_planner(setting, plan_spec)
        out_dir = Path(cfg["output_dir"]) / "search" / f"{cid}_s{seed}"
        _move_aside(out_dir)
        result = backend.plan_arm(model, planner, p["search_pairs"], out_dir, device, alpha, int(ps["search"]["seed"]),
                                  int(ps["search"]["n_evals"]))
        result.update(setting_id=cid, setting=setting, planner_applied=planner_setting(planner), pairs_role="search")
    elif stage == "efficiency":
        setting = setting_of(cfg, cid)
        planner = setting_planner(setting, plan_spec)
        result = backend.efficiency(model, planner, p["search_pairs"], cfg["efficiency"], device, alpha,
                                    int(ps["search"]["seed"]), pair_index=0)
        result.update(setting_id=cid, setting=setting, pairs_file=str(p["search_pairs"]),
                      pairs_sha256=file_sha256(p["search_pairs"]))
    elif stage == "evaluate_selected":
        setting = read_selected(p["selected"], plan_spec)
        planner = setting_planner(setting, plan_spec)
        ov = cfg["datasets"]["pusht"]["plan"]["overrides"]
        out_dir = Path(cfg["output_dir"]) / "evaluate_selected" / f"s{seed}_plan"
        _move_aside(out_dir)
        result = backend.plan_arm(model, planner, p["eval_pairs"], out_dir, device, alpha, int(ov["seed"]),
                                  int(ov["n_evals"]))
        result.update(setting_id=setting.get("setting_id"), setting=setting, planner_applied=planner_setting(planner),
                      pairs_role="eval", selected_planner_sha256=file_sha256(p["selected"]))
    else:
        raise ValueError(f"unit {unit} is not run by this runner")
    result.update(model_seed=model_seed, checkpoint=str(ckpt), checkpoint_sha256=file_sha256(ckpt),
                  stage_seconds=time.time() - start, smoke=smoke, unit=[stage, cid, seed],
                  finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    if precision:
        result.update(precision)
    result["non_finite_keys"] = find_non_finite(result)
    write_json_atomic(out_file, result)
    action_record.flush(out_file)
    return 0


def _move_aside(path: Path) -> None:
    if path.exists():
        path.rename(path.with_name(f"{path.name}.interrupted_{datetime.datetime.now():%Y%m%d_%H%M%S}"))


# ------------------------------------------------------------------------------------------------ results


def collect(cfg, ids: List[str], smoke: bool, errors: Dict[str, Any], waiting: Dict[str, List[str]]) -> Dict[str, Any]:
    from .pusht_protocol import judge_criterion, paired_bootstrap, read_json, seed_stats

    units: Dict[str, Any] = {}
    for u in all_units(cfg, ids, list(STAGES)):
        key = "/".join(str(x) for x in u if x is not None)
        f = unit_file(cfg, u)
        if key in errors:
            units[key] = errors[key]
        elif f.is_file():
            units[key] = read_json(f) or {"error": f"{f} is not readable"}
        elif key in waiting:
            units[key] = {"status": "waiting", "missing": waiting[key]}
    rep = cfg.get("report") or {}
    search = {}
    for c in ids:
        per_seed = {str(s): float(np.mean(units[f"search/{c}/{s}"]["episodes"]["success"])) for s in cfg["seeds"]
                    if isinstance((units.get(f"search/{c}/{s}") or {}).get("episodes"), dict)}
        eff = units.get(f"efficiency/{c}") or {}
        search[c] = {"setting": cfg["grid"][c], "success_search_pairs": seed_stats(per_seed, int(rep.get("std_ddof", 1)))
                     if per_seed else None, "total_ms_per_action_median": eff.get("total_ms_per_action_median"),
                     "wm_rollout_ms_per_action_median": eff.get("wm_rollout_ms_per_action_median")}
    selected = units.get("select")
    evals = {str(s): units.get(f"evaluate_selected/{s}") for s in cfg["seeds"]}
    own, per_seed_eval = {}, {}
    for s, node in evals.items():
        if node and isinstance((node.get("episodes") or {}).get("success"), list):
            own[s] = {"success": node["episodes"]["success"], "protocol": node.get("protocol"),
                      "pairs_sha256": node.get("pairs_sha256"), "smoke": bool(node.get("smoke"))}
            per_seed_eval[s] = float(np.mean(node["episodes"]["success"]))
    ref = {"plan_024": {"dir": cfg["checkpoints"]["dir"], "stage": "plan", "dataset": cfg["checkpoints"]["dataset"]}}
    verdict = {name: judge_criterion(name, dict(crit, arms=["default"]), {"default": own}, ref, cfg["seeds"], REPO_ROOT,
                                     smoke, rep.get("paired_bootstrap"), same_planner=False)
               for name, crit in (cfg.get("criteria") or {}).items()}
    return {"units": units, "search_table": search, "selected": selected and {
                k: selected.get(k) for k in ("setting_id", "n_taken_actions", "warm_start", "sub_planner")},
            "evaluate_selected": seed_stats(per_seed_eval, int(rep.get("std_ddof", 1))) if per_seed_eval else None,
            "verdict": verdict}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .experiment import load_config, provenance, upload, write_json

    config_path = Path(args.config).resolve()
    cfg, _ = load_config(config_path, args.smoke)
    ids = grid_ids(cfg, config_path, args.smoke)
    if args.unit:
        return run_unit(cfg, config_path, args.smoke, args.unit)
    if args.fetch_deps:
        return fetch_deps(cfg)
    if args.check:
        return check(cfg, args, ids)

    stages = [s for s in STAGES if s in stages_of(cfg, args)]
    code = check(cfg, args, ids)
    if code == 1:
        return 1
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    errors: Dict[str, Any] = {}
    waiting: Dict[str, List[str]] = {}
    ran, timings, t_start = 0, {}, time.time()
    prov = provenance(cfg, config_path, args.smoke)
    results_name = "results_smoke.json" if args.smoke else "results.json"

    def save(final: bool = False) -> None:
        body = collect(cfg, ids, args.smoke, errors, waiting)
        if not [k for k, v in body["units"].items() if v.get("status") != "waiting"]:
            return
        data = {"name": cfg["name"], "seeds": cfg["seeds"], "provenance": prov, "approved": cfg.get("approved"),
                "timings_seconds": timings, **body, "failed_units": list(errors), "waiting_units": list(waiting)}
        if final:
            prov["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            data["wall_seconds"] = time.time() - t_start
        write_json(out_dir / results_name, data)

    for unit in all_units(cfg, ids, stages):
        key = "/".join(str(x) for x in unit if x is not None)
        f = unit_file(cfg, unit)
        if args.force and f.is_file():
            f.rename(f.with_name(f.name + f".replaced_{datetime.datetime.now():%Y%m%d_%H%M%S}"))
        if f.is_file():
            log(f"{key}: already done, skipped")
            continue
        miss = missing_for(cfg, ids, unit)
        if unit[0] in ("select", "evaluate_selected") and any(k.startswith(("search/", "efficiency/", "select")) for k in errors):
            errors[key] = {"error": "not run: an earlier unit failed"}
            log(f"{key}: NOT RUN (an earlier unit failed)")
            continue
        if miss:
            waiting[key] = miss
            log(f"{key}: WAITING for {miss}")
            continue
        cmd = [sys.executable, "-u", "-m", "lehami.pusht_tune", "--config", str(config_path), "--unit", unit[0],
               unit[1] or "-", "-" if unit[2] is None else str(unit[2])] + (["--smoke"] if args.smoke else [])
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
