"""Scratch diagnostic (no runner change): does the DMC runner's own plan unit reproduce itself?

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 python -m lehami.diag_dmc_replan --experiment experiments/033_s1_cartpole_upgrade1 \
        --out /workspace/diag033 --seed 0 [--init-seeds 1000,1001,1002] [--repeat 2] [--sequence] [--fp32] [--deterministic]

It calls the SAME code path as ``dmc_runner.run_unit`` for the unit ``plan / seed / eval/<primary label>``: the runner's
``load_config`` cfg, ``planning_precision.apply(cfg, True)`` before anything is built, then ``dmc_runner.unit_plan`` (checkpoint,
ratio r, lambda_K, plan_seed, CEM, generator_for(plan_seed, init_seed), env, goal all resolved inside it). Nothing is written
outside ``--out`` (one ``diag.json``); the original unit json is only read.

Parts (each recorded in diag.json):
  probe      the first CEM call of init seed S, run ``--probe-repeats`` times with the identical generator seed and inputs.
             If the results are not bit-identical, the planner itself is non-deterministic on this GPU (no env, no episode state).
  isolated   ``--repeat`` runs of unit_plan restricted to ``--init-seeds`` (default: the first 3 of the original unit), each in
             this process but with a fresh adapter / env (unit_plan builds them). Recorded: return, reach, first divergence step
             of the executed actions between the repeats, and the original unit json's return for the same seed.
  sequence   (``--sequence``) one run of the full original init-seed list in the original order, so any state that carries over
             between episodes of the runner's loop is present; reports the first K episodes against the original and the mean
             over all episodes against the original's mean.
Variants: ``--fp32`` (planning_precision fp32 instead of the config's), ``--deterministic`` (torch.use_deterministic_algorithms
(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8). Run once without and once with to see whether it removes the run-to-run spread.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def first_divergence(a: np.ndarray, b: np.ndarray) -> Optional[int]:
    """Index of the first action row where a and b differ (None if identical, or the shorter length if the lengths differ)."""
    n = min(len(a), len(b))
    diff = np.nonzero(np.any(a[:n] != b[:n], axis=tuple(range(1, a.ndim))))[0]
    if len(diff):
        return int(diff[0])
    return None if len(a) == len(b) else n


def env_report() -> Dict[str, Any]:
    import torch

    t = torch.backends
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_benchmark": t.cudnn.benchmark, "cudnn_deterministic": t.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "allow_tf32_matmul": t.cuda.matmul.allow_tf32, "allow_tf32_cudnn": t.cudnn.allow_tf32,
            "sdp_flash": t.cuda.flash_sdp_enabled(), "sdp_mem_efficient": t.cuda.mem_efficient_sdp_enabled(),
            "sdp_math": t.cuda.math_sdp_enabled(), "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}


def run_once(cfg, seed: int, sub: str, ids: Optional[List[int]]):
    from . import action_record as ar
    from . import dmc_runner as dr
    from . import planning_precision

    planning_precision.apply(cfg, True)  # as run_unit: before any model is built
    ar.enable()
    keep = dr.episode_ids
    if ids is not None:
        dr.episode_ids = lambda c, which, smoke: list(ids)
    t0 = time.time()
    try:
        res = dr.unit_plan(cfg, False, seed, sub)
    finally:
        dr.episode_ids = keep
    acts = {i: a for i, a in ar._DMC}
    ar.clear()
    return res, acts, time.time() - t0


def probe(cfg, seed: int, sub: str, init_seed: int, repeats: int) -> Dict[str, Any]:
    """The first CEM call of ``init_seed`` repeated with identical inputs and generator seed."""
    import torch

    from . import dmc_runner as dr
    from . import planning_precision
    from .dmc_mpc import CemPlanner, generator_for
    from .train import set_seed

    planning_precision.apply(cfg, True)
    set_seed(seed)
    dev = dr.device_of(cfg)
    manifest = dr.read_manifest(cfg)
    env = dr.make_env(cfg, manifest)
    plan = cfg["plan"]
    lam = 0.0
    label = sub.partition("/")[2]
    ratio = dr.ratio_of(cfg, seed)
    lam = float(label[1:]) * ratio
    adapter = dr.make_adapter(cfg, seed, dev, lam)
    goal = adapter.goal(dr.load_goal(dr.paths(cfg)["goal"]))
    cem = dr.cem_of(cfg)
    n_hist = int(plan["obs_history"])
    env.reset(seed=init_seed)
    frame = env.render()
    frames = np.stack([frame] * n_hist)
    prev = np.zeros((max(n_hist - 1, 0), env.action_dim), np.float32) if n_hist > 1 else None
    outs = []
    for _ in range(repeats):
        ctx = adapter.context(frames, prev)
        mu = CemPlanner(adapter, cem, dev).plan(ctx, goal, generator_for(dev, int(plan["seed"]), init_seed), None)
        outs.append(mu.detach().cpu().numpy())
    d = [float(np.abs(o - outs[0]).max()) for o in outs[1:]]
    return {"init_seed": init_seed, "repeats": repeats, "max_abs_diff_vs_first": d, "bit_identical": all(x == 0.0 for x in d),
            "first_plan_first_action": [float(x) for x in outs[0][0]]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True, help="directory for diag.json (created); nothing else is written")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seeds", default=None, help="comma list; default the first 3 of the original unit")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--probe-repeats", type=int, default=5)
    ap.add_argument("--sequence", action="store_true", help="also run the full original init-seed list in the original order")
    ap.add_argument("--first-k", type=int, default=3)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "4")
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from . import dmc_runner as dr
    from .experiment import load_config

    cfg, _ = load_config(Path(a.experiment) / "config.yaml", False)
    if a.fp32:
        cfg["planning_precision"] = "fp32"
    if a.deterministic:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
    from . import planning_precision

    planning_precision.apply(cfg, True)  # once here so the recorded env below is the env the runs see (earlier version recorded it before apply)
    label = dr.primary_label(cfg, a.seed)
    sub = f"eval/{label}"
    orig = json.loads(dr.unit_file(cfg, ("plan", a.seed, sub)).read_text())
    orig_ret = {int(e["init_seed"]): float(e["return"]) for e in orig["episodes"]}
    all_ids = [int(e["init_seed"]) for e in orig["episodes"]]
    ids = [int(x) for x in a.init_seeds.split(",")] if a.init_seeds else all_ids[:a.first_k]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: Dict[str, Any] = {"experiment": Path(a.experiment).name, "unit": ["plan", a.seed, sub], "variant": {"fp32": a.fp32, "deterministic": a.deterministic},
                           "original": {"returns": orig_ret, "precision": orig.get("planning_precision"), "plan_seed": orig.get("plan_seed"),
                                        "mean_return": orig.get("return")},
                           "init_seeds": ids, "env_after_planning_precision_apply": env_report()}

    def save():
        (out_dir / "diag.json").write_text(json.dumps(rep, indent=2, default=str))

    save()
    rep["probe"] = probe(cfg, a.seed, sub, ids[0], a.probe_repeats)
    save()
    runs, acts_all = [], []
    for r in range(a.repeat):
        res, acts, secs = run_once(cfg, a.seed, sub, ids)
        acts_all.append(acts)
        runs.append({"repeat": r, "seconds": round(secs, 1), "returns": {int(e["init_seed"]): float(e["return"]) for e in res["episodes"]},
                     "reach": {int(e["init_seed"]): float(e["reach"]) for e in res["episodes"]},
                     "note": "unit_plan's result has no planning_precision key (run_unit adds it), so none is recorded per run"})
        save()
    rep["isolated"] = {"runs": runs, "first_divergence_step_between_run0_and_run1": (
        {str(i): first_divergence(acts_all[0][i], acts_all[1][i]) for i in ids} if len(acts_all) > 1 else None),
        "note": "step = index of the executed action (one record step = action_repeat env steps); None = identical"}
    save()
    if a.sequence:
        res, acts, secs = run_once(cfg, a.seed, sub, None)
        rets = {int(e["init_seed"]): float(e["return"]) for e in res["episodes"]}
        rep["sequence"] = {"seconds": round(secs, 1), "returns": rets, "mean_return": float(np.mean(list(rets.values()))),
                           "original_mean_return": float(np.mean(list(orig_ret.values()))),
                           "first_k": {str(i): {"sequence": rets[i], "original": orig_ret[i]} for i in all_ids[:a.first_k]},
                           "first_divergence_step_vs_isolated_run0": {str(i): first_divergence(acts[i], acts_all[0][i]) for i in ids if i in acts and i in acts_all[0]}}
        save()
    print(json.dumps({k: rep.get(k) for k in ("probe", "isolated")}, indent=1, default=str)[:3000])
    print(f"wrote {out_dir / 'diag.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
