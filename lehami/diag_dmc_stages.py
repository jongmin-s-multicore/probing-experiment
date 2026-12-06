"""Scratch diagnostic: WHERE does a fresh build of the DMC planning pieces first differ bit-wise from the previous one?

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 python -m lehami.diag_dmc_stages --experiment experiments/033_s1_cartpole_upgrade1 \
        --out /workspace/diag033_stages [--init-seed 1000] [--builds 4] [--deterministic] [--fp32]

``diag_dmc_replan`` showed: a CEM call repeated on one built adapter / goal / context is bit-identical, but two ``unit_plan``
calls (each builds env, model, goal, context itself) differ at the very first executed action. This script rebuilds each piece
``--builds`` times in ONE process, with the runner's own functions (``dmc_runner.make_env`` / ``make_adapter`` / ``load_goal`` /
``adapter.goal`` / ``adapter.context`` / ``CemPlanner.plan`` with ``generator_for``) and writes sha256 of the bytes of:
  frame      env.reset(seed) + env.render()                       (fresh DmcEnv each build)
  weights    all parameters and buffers of the loaded model        (fresh make_adapter each build)
  goal       adapter.goal tokens                                    (fresh adapter)
  context    adapter.context tokens of [frame] * obs_history        (fresh adapter, frame of this build)
  context_x  the same with the frame of build 0 (separates the encoder from the renderer)
  plan       the first CEM mean of this build's pieces
  plan_x     the first CEM mean with build 0's frame, build 0's adapter and goal (only the CEM runs again)
Only ``diag.json`` under --out is written. The first stage whose hash differs between builds is the cause's location.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def h(x) -> str:
    import torch

    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def model_hash(model) -> str:
    import torch

    d = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        d.update(k.encode())
        d.update(v.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()[:16]


def first_diff(rows: List[Dict[str, Any]], stages: List[str]) -> Dict[str, Any]:
    out = {}
    for s in stages:
        vals = [r[s] for r in rows]
        out[s] = {"all_equal": len(set(vals)) == 1, "distinct": len(set(vals))}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seed", type=int, default=1000)
    ap.add_argument("--builds", type=int, default=4)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "4")
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from . import dmc_runner as dr
    from . import planning_precision
    from .diag_dmc_replan import env_report
    from .dmc_mpc import CemPlanner, generator_for
    from .experiment import load_config
    from .train import set_seed

    cfg, _ = load_config(Path(a.experiment) / "config.yaml", False)
    if a.fp32:
        cfg["planning_precision"] = "fp32"
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    planning_precision.apply(cfg, True)
    dev = dr.device_of(cfg)
    manifest = dr.read_manifest(cfg)
    plan = cfg["plan"]
    sub = f"eval/{dr.primary_label(cfg, a.seed)}"
    lam = float(sub.partition("/")[2][1:]) * dr.ratio_of(cfg, a.seed)
    cem = dr.cem_of(cfg)
    n_hist = int(plan["obs_history"])
    goal_img = dr.load_goal(dr.paths(cfg)["goal"])
    rows, keep = [], {}
    for b in range(a.builds):
        set_seed(a.seed)  # as unit_plan
        env = dr.make_env(cfg, manifest)
        env.reset(seed=a.init_seed)
        frame = env.render()
        adapter = dr.make_adapter(cfg, a.seed, dev, lam)
        goal = adapter.goal(goal_img)
        prev = np.zeros((max(n_hist - 1, 0), env.action_dim), np.float32) if n_hist > 1 else None
        ctx = adapter.context(np.stack([frame] * n_hist), prev)
        planner = CemPlanner(adapter, cem, dev)
        mu = planner.plan(ctx, goal, generator_for(dev, int(plan["seed"]), a.init_seed), None)
        if b == 0:
            keep = {"frame": frame, "adapter": adapter, "goal": goal, "ctx": ctx}
        ctx_x = keep["adapter"].context(np.stack([keep["frame"]] * n_hist), prev)
        mu_x = CemPlanner(keep["adapter"], cem, dev).plan(ctx_x, keep["goal"], generator_for(dev, int(plan["seed"]), a.init_seed), None)
        rows.append({"build": b, "frame": h(frame), "weights": model_hash(adapter.model), "goal": h(torch.cat([goal["z_k"].flatten(), goal["z_v"].flatten()])),
                     "context": h(torch.cat([ctx["z_k"].flatten(), ctx["z_v"].flatten()])),
                     "context_x": h(torch.cat([ctx_x["z_k"].flatten(), ctx_x["z_v"].flatten()])), "plan": h(mu), "plan_x": h(mu_x),
                     "first_action": [float(x) for x in mu[0].cpu()]})
        del env
    stages = ["frame", "weights", "goal", "context", "context_x", "plan", "plan_x"]
    rep = {"experiment": Path(a.experiment).name, "unit": ["plan", a.seed, sub], "init_seed": a.init_seed, "variant": {"fp32": a.fp32, "deterministic": a.deterministic},
           "env_after_planning_precision_apply": env_report(), "builds": rows, "summary": first_diff(rows, stages)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diag.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["summary"], indent=1))
    print(f"wrote {out / 'diag.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
