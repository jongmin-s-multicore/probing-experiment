"""Qualitative RE-PLAN (user decision 2026-12-06): re-run ONLY the default arm of training seed ``--seed`` on a small
subset of the episodes / pairs the original unit recorded, with the executed actions recorded, then render them.

    python -m lehami.qualitative_replay --experiment experiments/0XX_name --replan --seed 0 [--max-episodes 3] [--list] [--force]

Writes ONLY under ``<output_dir>/qualitative/`` (``--out`` to move it):
    units/<same relative path as the original unit json>      the re-plan's own unit json (never the original)
    units/<stem>.actions.npz                                   the executed actions (episode_ids, actions, action_len)
    plan_dirs/<stem>/, pairs/<stem>_subset.pkl                 thread0's working directory of the re-plan, the subset pairs file
    <unit>/epNNNN_<success|fail>.gif|png, qualitative.json     the renders and the record
Existing unit jsons, results.json, plan dirs and checkpoints are only read.

Subset: the first N episodes the ORIGINAL unit json records as successful and the first N as failed (by index).
Which unit (default arm only):
    DMC 033 / 034 / 038 / 039   plan eval unit of ``dmc_runner.primary_label`` (the lambda_K arm the verdict reads), 1 unit
    044                         plan eval/m0 of each token setting in config ``settings`` (the (8, 8) reference is not run)
    Push-T 024                  pusht/s<seed>/plan.json              (bench.plan)
    Push-T 032 / 035 / 036 / 037  pusht/s<seed>/plan_default.json    (pusht_runner arm default)
    Push-T 031                  evaluate_selected/s<seed>.json       (the selected setting)
    028 DINO-WM                 pusht/plan_vision_only_default.json  (NOT proprio_released, it has visuals already)
    029 / 030 DINO-WM DMC       plan eval/dinowm of the seed (plan_eval_dinowm.json), dmc_runner mode 'dinowm' (user 2026-12-07)
Same planner settings and planning_precision as the original. DMC: per-episode seeding (generator_for(plan_seed, init_seed),
batch size 1) so the plans reproduce the original up to GPU non-determinism; the recorded and the replanned return are both
stored with a 'differs' flag. Push-T: a batch of just the picked pairs from the same pairs file, so the batch composition
(and the CEM random draws) differ from the original run: the re-plans are ILLUSTRATIONS of the planner on those pairs, not
reproductions; qualitative.json says so per unit.

Safety: one process per experiment (flock on qualitative/.replan.lock), OMP / MKL threads default 4, torch threads 4,
CUDA_VISIBLE_DEVICES is honoured (nothing here sets a device). ``--list`` prints the plan and a time estimate and writes nothing.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import qualitative_replay as qr

REPO_ROOT = qr.REPO_ROOT
PUSHT_NOTE = ("Push-T re-plan: a batch of only the picked pairs from the same pairs file, same planner settings and "
              "planning_precision; batch composition and CEM random draws differ from the original run, so these are "
              "illustrations, not exact reproductions of the original episodes")
DMC_NOTE = ("DMC re-plan: batch size 1, generator seeded by (plan_seed, init_seed) as in the original run; expected to "
            "reproduce the original episode up to GPU non-determinism (see replanned_differs_from_recorded)")
LOAD_MINUTES = 1.0  # model + simulator start-up allowance of the estimate (estimate)


class Target:
    def __init__(self, label: str, orig_json: Path, kind: str, run: Callable[[List[int], Path, Path], Dict[str, Any]],
                 pairs_file: Optional[Path] = None):
        self.label, self.orig_json, self.kind, self.run, self.pairs_file = label, orig_json, kind, run, pairs_file


# ------------------------------------------------------------------------------------------------ subset pairs


def write_subset_pairs(src: Path, ids: List[int], dst: Path) -> Path:
    with open(src, "rb") as f:
        d = pickle.load(f)
    idx = np.asarray(ids, dtype=np.int64)

    def take(x):
        if x is None:
            return None
        if isinstance(x, dict):
            return {k: take(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(x[i] for i in ids)
        return x[idx]

    out = dict(d)
    for key in ("obs_0", "obs_g", "state_0", "state_g", "gt_actions"):
        if key in d:
            out[key] = take(d[key])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(out, f)
    return dst


def stamp(res: Dict[str, Any], precision: Optional[Dict[str, Any]], unit: List[Any]) -> Dict[str, Any]:
    """The fields the runners add to a unit json: the precision record of ``planning_precision.apply``, smoke, unit, time."""
    import datetime

    if precision:
        res.update(precision)
    res.update(smoke=False, unit=unit, finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    return res


def ckpt_info(path) -> Dict[str, Any]:
    from .benchmarks import file_sha256

    p = Path(path)
    return {"path": str(p), "sha256": file_sha256(p) if p.is_file() else None}


# fields that must be equal between the original unit json and the re-plan (config resolved the same way); dotted = nested
COMPARE_KEYS = ["planning_precision", "allow_tf32", "allow_tf32_cudnn", "protocol", "planner_applied", "setting", "setting_id",
                "alpha", "checkpoint", "checkpoint_sha256", "model_weights", "weights_used", "model_config", "cem", "lambda_k", "r",
                "label", "multiple", "obs_history", "record_steps", "plan_seed", "data", "effective_setting", "model"]
# differences that are expected by construction (subset batch): removed from 'protocol' before comparing
EXPECTED_PROTOCOL_DIFF = ("n_evals", "goal_file_path")


def _norm(key: str, v: Any) -> Any:
    if key == "protocol" and isinstance(v, dict):
        v = {k: x for k, x in v.items() if k not in EXPECTED_PROTOCOL_DIFF}
    if key == "effective_setting" and isinstance(v, dict):
        v = {k: x for k, x in v.items() if k != "planner_last"}  # iterations / check log depend on the batch
    return json.loads(json.dumps(v, default=str, sort_keys=True))


def compare_configs(orig: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Per key of COMPARE_KEYS present in either unit json: equal / differs / only_in_original / only_in_replan."""
    out: Dict[str, Any] = {}
    for k in COMPARE_KEYS:
        a, b = k in orig, k in new
        if not a and not b:
            continue
        if a and b:
            x, y = _norm(k, orig[k]), _norm(k, new[k])
            out[k] = "equal" if x == y else {"status": "differs", "original": x, "replan": y}
        else:
            out[k] = "only_in_original" if a else "only_in_replan"
    # a key only the re-plan has (extra provenance) is information, not a mismatch
    out["_all_equal"] = all(v in ("equal", "only_in_replan") for k, v in out.items() if k != "_all_equal")
    return out


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)  # inside qualitative/ only
    path.mkdir(parents=True)
    return path


# ------------------------------------------------------------------------------------------------ families


def _device(cfg):
    from .train import resolve_device

    return resolve_device(cfg.get("device", "auto"))


def _dmc_target(cfg: Dict[str, Any], seed: int, label: str, sub: str) -> Target:
    from . import dmc_runner as dr

    orig = dr.unit_file(cfg, ("plan", seed, sub))

    def run(ids: List[int], work: Path, pairs: Path) -> Dict[str, Any]:
        from . import planning_precision

        precision = planning_precision.apply(cfg, True)
        keep = dr.episode_ids
        dr.episode_ids = lambda c, which, smoke: list(ids)  # unit_plan looks it up at call time
        try:
            res = dr.unit_plan(cfg, False, seed, sub)
        finally:
            dr.episode_ids = keep
        if dr.mode(cfg) == "dinowm":  # the runner's own resolution (dmc_runner.load_dinowm / dinowm_eval.load_wm)
            tj = json.loads(dr.unit_file(cfg, ("train", seed, "-")).read_text())
            epoch = str(cfg["dinowm"]["train"].get("checkpoint", "latest"))
            ckpt = Path(tj["ckpt_base_path"]) / "outputs" / tj["model_name"] / "checkpoints" / f"model_{epoch}.pth"
        else:  # dmc_runner.load_lehami
            ckpt = dr.seed_dir(cfg, seed) / "train" / "best.pt"
        res["qualitative_replan"] = {"note": DMC_NOTE, "init_seeds": list(ids), "checkpoint": ckpt_info(ckpt)}
        return stamp(res, precision, ["plan", seed, sub])

    return Target(label, orig, "dmc", run)


def _targets_pusht_arms(cfg: Dict[str, Any], seed: int) -> List[Target]:
    from . import pusht_runner as pr
    from .benchmarks import make_benchmark
    from .pusht_protocol import planner_setting, resolve_arm
    from .train import set_seed as seed_everything

    p = pr.paths(cfg)
    spec = cfg["datasets"]["pusht"]
    orig = pr.unit_file(cfg, ("plan", seed, "default"))

    def run(ids, work, pairs):
        from . import planning_precision

        precision = planning_precision.apply(cfg, True)
        plan_spec = spec["plan"]
        planner, setting = resolve_arm("default", plan_spec, REPO_ROOT, p["wallclock_select"])
        alpha = float(((plan_spec.get("lehami_overrides") or {}).get("objective") or {}).get("alpha", 0))
        ov = plan_spec["overrides"]
        seed_everything(seed)
        bench = make_benchmark(spec, seed, cfg["thread0_dir"])
        backend = pr._backend(bench)
        ckpt = p["dir"] / f"s{seed}" / "train" / "best.pt"
        model = bench.load_model(ckpt, _device(cfg))
        res = backend.plan_arm(model, planner, pairs, work, _device(cfg), alpha, int(ov["seed"]), len(ids))
        res.update(arm="default", setting=setting, planner_applied=planner_setting(planner))
        # the provenance block of pusht_runner.run_unit
        res.update(model_seed=seed, checkpoint=str(ckpt), checkpoint_sha256=ckpt_info(ckpt)["sha256"],
                   weights_used=getattr(model, "weights_used", None), model_config=model.config)
        return stamp(res, precision, ["plan", seed, "default"])

    return [Target("default", orig, "pusht", run, p["pairs"])]


def _targets_pusht_024(cfg: Dict[str, Any], seed: int) -> List[Target]:
    from .benchmarks import fixed_pairs_file, make_benchmark
    from .train import set_seed

    spec0 = cfg["datasets"]["pusht"]
    out = Path(cfg["output_dir"]) / "pusht"
    orig = out / f"s{seed}" / "plan.json"
    pairs0 = fixed_pairs_file(spec0["plan"]) or (out / "plan_pairs.pkl")

    def run(ids, work, pairs):
        from . import planning_precision

        precision = planning_precision.apply(cfg, True)
        spec = copy.deepcopy(spec0)
        spec["plan"]["pairs_file"] = str(pairs)
        spec["plan"]["overrides"]["n_evals"] = len(ids)
        set_seed(seed)
        bench = make_benchmark(spec, seed, cfg["thread0_dir"])
        ckpt = out / f"s{seed}" / "train" / "best.pt"
        model = bench.load_model(ckpt, _device(cfg))
        res = bench.plan(model, work, _device(cfg), pairs)
        res["qualitative_replan"] = {"checkpoint": ckpt_info(ckpt), "weights_used": getattr(model, "weights_used", None)}
        return stamp(res, precision, ["pusht", seed, "plan"])

    return [Target("plan", orig, "pusht", run, pairs0)]


def _targets_tune(cfg: Dict[str, Any], seed: int) -> List[Target]:
    from . import pusht_tune as pt
    from .benchmarks import make_benchmark
    from .pusht_protocol import planner_setting, read_selected, setting_planner
    from .train import set_seed

    p = pt.paths(cfg)
    orig = pt.unit_file(cfg, ("evaluate_selected", None, seed))

    def run(ids, work, pairs):
        from . import planning_precision

        precision = planning_precision.apply(cfg, True)
        plan_spec = pt.plan_spec_of(cfg)
        setting = read_selected(p["selected"], plan_spec)
        planner = setting_planner(setting, plan_spec)
        ov = cfg["datasets"]["pusht"]["plan"]["overrides"]
        alpha = float(cfg["objective"]["alpha"])
        set_seed(seed)
        bench = make_benchmark(cfg["datasets"]["pusht"], seed, cfg["thread0_dir"])
        if hasattr(bench, "plan_arm"):
            backend = bench
        else:
            from .pusht_eval import Thread0Arms

            backend = Thread0Arms(bench)
        ckpt = p["ckpt"](seed)
        model = bench.load_model(ckpt, _device(cfg))
        res = backend.plan_arm(model, planner, pairs, work, _device(cfg), alpha, int(ov["seed"]), len(ids))
        res.update(setting_id=setting.get("setting_id"), setting=setting, planner_applied=planner_setting(planner))
        res.update(model_seed=seed, checkpoint=str(ckpt), checkpoint_sha256=ckpt_info(ckpt)["sha256"])  # as pusht_tune.run_unit
        return stamp(res, precision, ["evaluate_selected", None, seed])

    return [Target("selected", orig, "pusht", run, p["eval_pairs"])]


def _targets_dinowm(cfg: Dict[str, Any], seed: int) -> List[Target]:
    from . import dinowm_eval as de
    from . import dinowm_runner as dw
    from .benchmarks import use_thread0

    p = dw.paths(cfg)
    spec = cfg["datasets"]["pusht"]
    orig = dw.unit_file(cfg, ("plan", "vision_only", "default"))
    seed = cfg["seeds"][0]

    def run(ids, work, pairs):
        from . import planning_precision

        precision = planning_precision.apply(cfg, True)
        use_thread0(cfg["thread0_dir"])
        train_json_f = dw.unit_file(cfg, ("train", None, None))
        train_json = json.loads(train_json_f.read_text()) if train_json_f.is_file() else None
        bench = de.make_bench(spec, seed, cfg["thread0_dir"])
        src = dw._model_source(cfg, "vision_only", train_json)
        wm, model_cfg = de.load_wm(src["ckpt_base_path"], src["model_name"], src["model_epoch"], _device(cfg))
        plan_spec = copy.deepcopy(spec["plan"])
        plan_spec["overrides"]["n_evals"] = len(ids)
        res = de.run_plan(bench, wm, "default", src["alpha"], plan_spec, pairs, work, REPO_ROOT, int(model_cfg.num_hist))
        res["checkpoint"] = dict(src)
        res["model"] = "vision_only"
        ck = Path(src["ckpt_base_path"]) / "outputs" / src["model_name"] / "checkpoints" / f"model_{src['model_epoch']}.pth"
        res["qualitative_replan"] = {"checkpoint": ckpt_info(ck)}
        return stamp(res, precision, ["plan", "vision_only", "default"])

    return [Target("vision_only/default", orig, "pusht", run, p["pairs"])]


def _load_run_py(experiment: Path):
    spec = importlib.util.spec_from_file_location("exp_run_044", experiment / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_targets(cfg: Dict[str, Any], experiment: Path, seed: int) -> List[Target]:
    from . import dmc_runner as dr

    if (cfg.get("datasets") or {}).get("pusht") is not None:
        if "dinowm" in cfg and "models" in cfg:
            return _targets_dinowm(cfg, seed)
        if "checkpoints" in cfg and "pairs" in cfg:
            return _targets_tune(cfg, seed)
        if (cfg["datasets"]["pusht"].get("plan") or {}).get("arms"):
            return _targets_pusht_arms(cfg, seed)
        return _targets_pusht_024(cfg, seed)
    if (cfg.get("data") or {}).get("manifest"):
        if dr.mode(cfg) == "dinowm":  # 029 / 030: the runner's plan unit is ("plan", seed, "eval/dinowm") (dmc_runner.all_units)
            return [_dmc_target(cfg, seed, "dinowm", "eval/dinowm")]
        if cfg.get("settings"):  # 044
            mod = _load_run_py(experiment)
            out = []
            for name in cfg["settings"]:
                c = mod.setting_cfg(cfg, name)
                t = _dmc_target(c, seed, f"{name}/m0", "eval/m0")
                t.orig_json = dr.unit_file(c, ("plan", seed, "eval/m0"))
                out.append(t)
            return out
        label = dr.primary_label(cfg, seed)
        if label is None:
            raise SystemExit("the verdict's lambda_K arm is not known yet (selection file missing)")
        return [_dmc_target(cfg, seed, label, f"eval/{label}")]
    raise SystemExit("cannot tell the experiment family")


# ------------------------------------------------------------------------------------------------ estimate


def estimate_minutes(info: Dict[str, Any], data: Dict[str, Any], picks, kind: str) -> Dict[str, Any]:
    if kind == "dmc":
        sec = [info["seconds"][i] for i, _ in picks if info["seconds"][i] is not None]
        m = (sum(sec) / 60.0 + LOAD_MINUTES) if sec else None
        basis = "sum of plan_seconds_total of the picked episodes in the original unit json + 1 min start-up (estimate)"
    else:
        s = data.get("stage_seconds")
        n_total = max(len(info["ids"]), 1)
        m = (float(s) / 60.0 * len(picks) / n_total + LOAD_MINUTES) if s else None
        upper = (float(s) / 60.0 + LOAD_MINUTES) if s else None
        basis = (f"stage_seconds of the original {n_total}-pair unit x {len(picks)}/{n_total} (the batch is cut to {len(picks)} pairs; "
                 "CEM cost is assumed proportional to the batch) + 1 min start-up (estimate); upper_bound_minutes = the whole unit's time")
        return {"estimated_gpu_minutes": None if m is None else round(m, 1), "upper_bound_minutes": None if upper is None else round(upper, 1), "basis": basis}
    return {"estimated_gpu_minutes": None if m is None else round(m, 1), "basis": basis}


# ------------------------------------------------------------------------------------------------ main


def outcomes_of(result: Dict[str, Any], ids: List[int], kind: str) -> Dict[int, Dict[str, Any]]:
    if kind == "dmc":
        return {int(e["init_seed"]): {"success": bool(e["reach"] >= 0.5), "return": float(e["return"])} for e in result["episodes"]}
    succ = result["episodes"]["success"]
    return {int(i): {"success": bool(succ[k]), "return": None} for k, i in enumerate(ids)}


def replan(experiment: Path, n: int, seed: int, out: Optional[Path], list_only: bool, force: bool,
           replayer_factory=qr.make_replayer) -> Dict[str, Any]:
    from .experiment import load_config
    from .pusht_protocol import write_json_atomic

    cfg, _ = load_config(Path(experiment) / "config.yaml", False)
    out_dir = Path(cfg["output_dir"])
    qdir = Path(out) if out else out_dir / "qualitative"
    if seed not in cfg["seeds"]:
        raise SystemExit(f"--seed {seed} is not a training seed of this experiment {cfg['seeds']}")
    targets = build_targets(cfg, Path(experiment), seed)
    report: Dict[str, Any] = {
        "experiment": Path(experiment).name, "mode": "replan", "seed": seed, "rule": qr.RULE, "max_per_outcome": n,
        "output_dir": str(out_dir), "return_tolerance": qr.RETURN_TOL, "grid": f"goal + frame 0, every {qr.STRIP_EVERY}th action, last",
        "episodes": [], "units": [], "errors": [], "needs_replanning": [], "no_episode_records": []}
    plan_items = []
    for t in targets:
        data = qr.read_json(t.orig_json)
        info = qr.unit_episodes(data) if data else None
        if info is None:
            report["errors"].append({"unit": str(t.orig_json), "error": "original unit json missing or without episodes"})
            continue
        picks = qr.select_episodes(info["success"], n)
        ids = [info["ids"][i] for i, _ in picks]
        plan_items.append((t, data, info, picks, ids))
        report["units"].append({"label": t.label, "original_unit": str(t.orig_json.relative_to(out_dir)), "episode_ids": ids,
                                "outcomes_recorded": [o for _, o in picks], **estimate_minutes(info, data, picks, t.kind),
                                "note": DMC_NOTE if t.kind == "dmc" else PUSHT_NOTE})
    report["estimated_gpu_minutes_total"] = round(sum(u["estimated_gpu_minutes"] or 0 for u in report["units"]), 1)
    if list_only:
        return report
    import fcntl

    qdir.mkdir(parents=True, exist_ok=True)
    lock = open(qdir / ".replan.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another replan process of this experiment holds qualitative/.replan.lock (one process per experiment)")
    try:
        from . import action_record

        try:
            import torch

            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        except ImportError:
            pass
        replayer = None
        for (t, data, info, picks, ids), meta in zip(plan_items, report["units"]):
            rel = t.orig_json.relative_to(out_dir)
            stem = str(rel.with_suffix("")).replace("/", "_")
            unit_out = qdir / "units" / rel
            side = unit_out.with_name(unit_out.stem + ".actions.npz")
            t0 = time.time()
            try:
                if force or not (unit_out.is_file() and side.is_file()):
                    pairs = write_subset_pairs(t.pairs_file, ids, qdir / "pairs" / f"{stem}_subset.pkl") if t.kind == "pusht" else None
                    action_record.enable()
                    res = t.run(ids, _fresh(qdir / "plan_dirs" / stem) if t.kind == "pusht" else qdir / "plan_dirs" / stem, pairs)
                    res.update(qualitative_replan=dict(res.get("qualitative_replan") or {}, episode_ids=ids,
                                                       original_unit=str(t.orig_json), seed=seed))
                    unit_out.parent.mkdir(parents=True, exist_ok=True)
                    write_json_atomic(unit_out, res)
                    if action_record.flush(unit_out, ids) is None:
                        raise RuntimeError("the re-plan recorded no actions")
                    meta["replan_seconds"] = round(time.time() - t0, 1)
                else:
                    res = json.loads(unit_out.read_text())
                    meta["replan_seconds"] = None
                    meta["reused_existing"] = True
                meta["config_check"] = compare_configs(data, res)
                outcomes = outcomes_of(res, ids, t.kind)
                if replayer is None:
                    import yaml

                    replayer = replayer_factory(yaml.safe_load((Path(experiment) / "config.yaml").read_text()))
                rdata = dict(data, pairs_file=str(t.pairs_file) if t.pairs_file else data.get("pairs_file"))
                src = qr.actions_source(t.orig_json, rdata, info, side=side)
                qr.render_unit(replayer, qdir, str(rel), info, picks, src, report, replanned=outcomes,
                               actions_origin=f"re-plan sidecar {side.relative_to(qdir)}")
            except Exception as err:  # recorded, not hidden; the next target still runs
                import traceback

                report["errors"].append({"unit": str(rel), "error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-1500:]})
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    report["n_replayed"] = len(report["episodes"])
    report["n_differs"] = sum(1 for e in report["episodes"] if e.get("differs"))
    report["n_replanned_differs"] = sum(1 for e in report["episodes"] if e.get("replanned_differs_from_recorded"))
    (qdir / "qualitative.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
