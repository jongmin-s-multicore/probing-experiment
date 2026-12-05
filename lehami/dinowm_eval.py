"""``rollout_long``, ``plan`` and ``efficiency`` for a DINO-WM checkpoint (experiments 028-030). Needs thread0.

A model is a thread0 checkpoint directory ``<ckpt_base_path>/outputs/<model_name>`` with ``hydra.yaml`` and
``checkpoints/model_<epoch>.pth`` (the released one, or the one the ``train`` stage wrote), loaded with thread0's own
``plan.load_model``.
"""
from __future__ import annotations

import json
import pickle
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .benchmarks import (Thread0Benchmark, deep_merge, file_sha256, jsonable, plan_protocol, run_planning,
                         use_thread0)
from .eval_metrics import synchronize_planning_device
from .ridge_probe import fit_ridge, pool_patches, push_t_errors, push_t_targets

DEFAULT_MPC = "planning.mpc.MPCPlanner"
PERIODIC_MPC = "lehami.dinowm_mpc.PeriodicCheckMPCPlanner"           # always warm-starts (rest of the last plan)
WARM_MPC = "lehami.pusht_mpc.WarmStartMPCPlanner"                   # C's subclass: honours warm_start (false: no memo actions)


def gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": None, "driver": None, "memory_total_mib": None}
    if torch.cuda.is_available():
        info["name"] = torch.cuda.get_device_name(0)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        if out:
            name, driver, mem = [x.strip() for x in out[0].split(",")]
            info.update(name=info["name"] or name, driver=driver, memory_total_mib=mem)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return info


# ---------------------------------------------------------------------------------------------- arms


def read_tuned_planner(path: Path, plan_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """031's ``selected_planner.json`` -> ``{"n_taken_actions", "sub_planner": {...}}``. The file is searched at the top
    level and under ``planner`` / ``selected``; its format is not fixed yet (031 has no run.py), so anything else is an
    error that names the missing keys."""
    data = json.loads(Path(path).read_text())
    if plan_spec is not None:  # same check as lehami.pusht_protocol.read_selected: same budget and check schedule
        for key in ("budget", "success_check"):
            if data.get(key) != plan_spec[key]:
                raise ValueError(f"{path}: {key} {data.get(key)} differs from this experiment's {plan_spec[key]}")
    for node in (data, data.get("planner"), data.get("selected"), (data.get("selected") or {}).get("planner")
                 if isinstance(data.get("selected"), dict) else None):
        if isinstance(node, dict) and "n_taken_actions" in node and isinstance(node.get("sub_planner"), dict):
            return {"n_taken_actions": int(node["n_taken_actions"]), "sub_planner": dict(node["sub_planner"]),
                    "warm_start": node.get("warm_start")}
    raise ValueError(f"{path}: expected keys n_taken_actions and sub_planner (top level or under planner/selected); "
                     f"found {list(data)}")


def arm_planner(arm: str, plan_spec: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """The ``planner`` dict for ``plan_protocol``'s config: arm values, the budget and the check schedule applied.

    ``max_iter = budget / n_taken_actions`` (must divide). The original ``MPCPlanner`` is used when the arm is
    thread0's own shape (H == k == check_every); otherwise ``PeriodicCheckMPCPlanner``."""
    spec = plan_spec["arms"][arm]
    if "planner_file" in spec:
        chosen = read_tuned_planner(root / spec["planner_file"], plan_spec)
        planner = {"n_taken_actions": chosen["n_taken_actions"], "sub_planner": chosen["sub_planner"]}
        if chosen.get("warm_start") is not None:
            planner["warm_start"] = bool(chosen["warm_start"])
    else:
        planner = {k: v for k, v in spec["planner"].items()}
    budget = int(plan_spec["budget"]["env_actions"])
    every = int(plan_spec["success_check"]["every_actions"])
    k = int(planner["n_taken_actions"])
    if budget % k:
        raise ValueError(f"arm {arm}: n_taken_actions {k} does not divide the budget {budget}")
    planner["max_iter"] = budget // k
    sub = dict(planner["sub_planner"])
    sub.setdefault("var_scale", 1)
    sub.setdefault("eval_every", 1)
    sub["target"] = "planning.cem.CEMPlanner"
    planner["sub_planner"] = sub
    plain = int(sub["horizon"]) == k == every
    warm = bool(planner.pop("warm_start", True))  # absent = True (the only behaviour before); 031 v1 files always have it
    planner["_target_"] = DEFAULT_MPC if plain else (PERIODIC_MPC if warm else WARM_MPC)
    if not plain and not warm:
        planner["warm_start"] = False  # WarmStartMPCPlanner kwarg; with warm_start true PeriodicCheckMPCPlanner is the same
    planner["name"] = "mpc_cem"
    if not plain:
        planner.update(check_every=every, arm_horizon=int(sub["horizon"]), arm_n_taken=k)
    return planner


# ---------------------------------------------------------------------------------------------- model


def load_wm(ckpt_base_path: str, model_name: str, model_epoch: str, device: torch.device):
    """thread0's own loading path (``plan.planning_main``): hydra.yaml + checkpoint -> ``(wm, model_cfg)``."""
    import plan as thread0_plan
    from omegaconf import OmegaConf

    model_path = Path(ckpt_base_path) / "outputs" / model_name
    model_cfg = OmegaConf.load(model_path / "hydra.yaml")
    ckpt = model_path / "checkpoints" / f"model_{model_epoch}.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    wm = thread0_plan.load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    return wm, model_cfg


def make_bench(spec: Dict[str, Any], seed: int, thread0_dir: str) -> Thread0Benchmark:
    return Thread0Benchmark(spec, seed, thread0_dir)


# ---------------------------------------------------------------------------------------------- plan


def run_plan(bench: Thread0Benchmark, wm, arm: str, alpha: float, plan_spec: Dict[str, Any], pairs_file: Path,
             out_dir: Path, root: Path, num_hist: int) -> Dict[str, Any]:
    """thread0's ``PlanWorkspace`` with ``wm`` on the fixed pairs, arm ``arm``, objective weight ``alpha`` (the weight
    of the proprio term in thread0's goal distance). Returns what ``benchmarks.run_planning`` returns plus the
    protocol, the pairs file hash and the check schedule."""
    use_thread0(bench.thread0)
    base_spec = {k: v for k, v in plan_spec.items() if k in ("base", "planner", "overrides")}
    protocol = plan_protocol(bench.thread0, base_spec)
    protocol["planner"] = arm_planner(arm, plan_spec, root)
    protocol["objective"]["alpha"] = alpha
    if not Path(pairs_file).is_file():
        raise FileNotFoundError(pairs_file)
    cfg = dict(protocol, goal_source="file", goal_file_path=str(Path(pairs_file).resolve()))
    _, trajectories = bench._load(num_hist + 1, need=("valid",))
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_planning(wm, trajectories["valid"], bench.spec["env"], bench.spec["frameskip"], cfg, out_dir)
    planner = protocol["planner"]
    sub = planner["sub_planner"]
    effective = {"n_taken_actions": int(planner["n_taken_actions"]), "horizon": int(sub["horizon"]),
                 "num_samples": int(sub["num_samples"]), "topk": int(sub["topk"]), "opt_steps": int(sub["opt_steps"]),
                 "var_scale": sub["var_scale"], "warm_start": bool(planner.get("warm_start", True)),
                 "planner_class": planner["_target_"],
                 "warm_start_note": "irrelevant when horizon == n_taken_actions (nothing is left to carry over)"}
    try:  # what the planner object really used (WarmStartMPCPlanner only), after PlanWorkspace's own overwrite
        from lehami.pusht_mpc import LAST

        if LAST:
            effective["planner_last"] = dict(LAST)
    except ImportError:
        pass
    return dict(result, protocol=protocol, arm=arm, alpha=alpha, pairs_file=str(pairs_file),
                pairs_sha256=file_sha256(pairs_file), effective_setting=effective)


# ---------------------------------------------------------------------------------------------- efficiency


def run_efficiency(bench: Thread0Benchmark, wm, arm: str, alpha: float, plan_spec: Dict[str, Any],
                   eff_cfg: Dict[str, Any], pairs_file: Path, root: Path, num_hist: int, seed: int) -> Dict[str, Any]:
    """Spec 4.4 for one model and arm: one episode (the first pair), ``plans`` CEM calls, the first ``discard_first``
    dropped, median over the rest. One CEM call = one MPC replanning; ms per executed action = call time / k.

    ``total``: the CEM call (observation / goal encoding, rollouts, objective; no simulator, no evaluator).
    ``wm_rollout``: the summed time of ``wm.rollout`` inside it. Both are measured after ``cuda.synchronize``."""
    use_thread0(bench.thread0)
    from planning.cem import CEMPlanner
    from planning.objectives import create_objective_fn
    from plan import DummyWandbRun
    from preprocessor import Preprocessor

    planner_cfg = arm_planner(arm, plan_spec, root)
    sub = planner_cfg["sub_planner"]
    k = int(planner_cfg["n_taken_actions"])
    _, trajs = bench._load(num_hist + 1, need=("valid",))
    dset = trajs["valid"]
    pre = Preprocessor(action_mean=dset.action_mean, action_std=dset.action_std, state_mean=dset.state_mean,
                       state_std=dset.state_std, proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
                       transform=dset.transform)
    device = next(wm.parameters()).device
    planner = CEMPlanner(horizon=int(sub["horizon"]), topk=int(sub["topk"]), num_samples=int(sub["num_samples"]),
                         var_scale=sub["var_scale"], opt_steps=int(sub["opt_steps"]), eval_every=int(sub["eval_every"]),
                         wm=wm, action_dim=dset.action_dim * bench.spec["frameskip"],
                         objective_fn=create_objective_fn(alpha=alpha, base=2, mode="last"), preprocessor=pre,
                         evaluator=None, wandb_run=DummyWandbRun(), log_filename=None)
    with open(pairs_file, "rb") as f:
        pairs = pickle.load(f)
    obs_0 = {key: np.asarray(v)[:1] for key, v in pairs["obs_0"].items()}
    obs_g = {key: np.asarray(v)[:1] for key, v in pairs["obs_g"].items()}

    rollout_seconds = [0.0]
    shapes: List[Any] = []
    original_rollout = wm.rollout

    def timed_rollout(*args, **kwargs):
        synchronize_planning_device(device)
        t0 = time.perf_counter()
        out = original_rollout(*args, **kwargs)
        synchronize_planning_device(device)
        rollout_seconds[0] += time.perf_counter() - t0
        return out

    hook = wm.predictor.register_forward_pre_hook(lambda m, inp: shapes.append(tuple(inp[0].shape)))
    wm.rollout = timed_rollout
    totals: List[float] = []
    rollouts: List[float] = []
    n_plans = int(eff_cfg["plans"])
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(n_plans):
            torch.manual_seed(seed + i)
            rollout_seconds[0] = 0.0
            synchronize_planning_device(device)
            t0 = time.perf_counter()
            planner.plan(obs_0=obs_0, obs_g=obs_g, actions=None)
            synchronize_planning_device(device)
            totals.append(time.perf_counter() - t0)
            rollouts.append(rollout_seconds[0])
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    finally:
        wm.rollout = original_rollout
        hook.remove()
    keep = slice(int(eff_cfg["discard_first"]), None)
    kept_total, kept_roll = totals[keep], rollouts[keep]
    if not kept_total:
        raise ValueError("efficiency.plans must be larger than discard_first")
    per_action = lambda xs: [1000.0 * x / k for x in xs]  # noqa: E731
    n_obs_frames = int(obs_0["visual"].shape[1])
    patches = shapes[0][1] // n_obs_frames if shapes else None  # the first predictor call sees the n_obs_frames start frames
    max_tokens = max((sh[1] for sh in shapes), default=None)
    per_action = lambda xs: [1000.0 * x / k for x in xs]  # noqa: E731
    return {
        "arm": arm, "alpha": alpha, "executed_actions_per_plan": k, "plans": n_plans,
        "discarded_first": int(eff_cfg["discard_first"]), "episodes": 1, "pair_index": 0,
        "planner": {key: planner_cfg[key] for key in ("n_taken_actions", "max_iter", "sub_planner")},
        "total_ms_per_action_median": statistics.median(per_action(kept_total)),
        "wm_rollout_ms_per_action_median": statistics.median(per_action(kept_roll)),
        "total_ms_per_action_all": per_action(totals), "wm_rollout_ms_per_action_all": per_action(rollouts),
        "peak_gpu_memory_allocated_bytes": peak,
        "rollout_tokens": {"patches_per_frame": patches, "num_hist": int(wm.num_hist),
                           "tokens_per_predictor_call_full_context": patches * int(wm.num_hist) if patches else None,
                           "max_tokens_seen_in_a_predictor_call": max_tokens,
                           "predictor_input_dim": shapes[0][2] if shapes else None,
                           "start_frames_in_obs_0": n_obs_frames,
                           "note": "read from the predictor's input shapes (batch, frames * patches, dim) during the timed plans; "
                                   "the action and proprio embeddings are concatenated along dim, not extra tokens (concat_dim 1)"},
        "gpu": gpu_info(),
        "scope": "CEM call only: no simulator, no evaluator (CEMPlanner evaluator=None, so no early stop either)",
    }


# ---------------------------------------------------------------------------------------------- rollout_long


@torch.no_grad()
def _encode_frames(wm, obs: Dict[str, torch.Tensor], device) -> torch.Tensor:
    """Visual latents ``(k, P, D)`` of the frames of one trajectory piece."""
    batch = {key: v.unsqueeze(0).to(device) for key, v in obs.items()}
    return wm.encode_obs(batch)["visual"][0]


@torch.no_grad()
def run_rollout_long(wm, trajs: Dict[str, Any], rl_cfg: Dict[str, Any], frameskip: int, device,
                     batch_size: int = 8) -> Dict[str, Any]:
    """Spec 4.5 on the validation trajectories (start at frame 0), real actions, open loop.

    ``one_frame``: the model gets frame 0; ``history``: its first ``num_hist`` frames. Per horizon h, only
    trajectories with at least ``h * frameskip + 1`` frames. Main metric: ridge-probe state error of the latent at step h
    (probe fitted on real frames of the train split), next to the probe error of the real latent at step h and at step 0.
    Secondary: ``MSE(pred_h, real_h) / MSE(real_0, real_h)`` as a ratio of means over the trajectories."""
    from einops import rearrange

    probe_cfg = rl_cfg["probe"]
    grid = int(probe_cfg.get("pool_grid", 7))
    train_d, val_d = trajs["train"], trajs["valid"]
    rng = np.random.RandomState(int(probe_cfg["seed"]))
    max_fit, per_ep = int(probe_cfg["max_fit_frames"]), 20
    feats, states, t0 = [], [], time.time()
    total = 0
    for ep in rng.permutation(len(train_d)):
        length = train_d.get_seq_length(int(ep))
        frames = np.sort(rng.choice(length, size=min(per_ep, length), replace=False)).tolist()
        obs, _, state, _ = train_d.get_frames(int(ep), frames)
        feats.append(pool_patches(_encode_frames(wm, obs, device), grid).cpu())
        states.append(state[:, :5].float())
        total += len(frames)
        if total >= max_fit:
            break
    x, s = torch.cat(feats)[:max_fit], torch.cat(states)[:max_fit]
    probe = fit_ridge(x, push_t_targets(s), probe_cfg["ridge_alphas"], seed=int(probe_cfg["seed"]), device=device)
    out: Dict[str, Any] = {
        "probe": {"n_fit_frames": int(x.shape[0]), "feature_dim": int(x.shape[1]), "pool_grid": grid,
                  "alpha": probe.alpha, "holdout_mse_by_alpha": {str(a): v for a, v in probe.holdout_mse.items()},
                  "targets": probe_cfg["targets"], "fit_split": probe_cfg["fit_split"],
                  "fit_seconds": time.time() - t0},
        "frameskip": frameskip, "num_hist": int(wm.num_hist), "results": {},
    }
    n_val = len(val_d)
    for start in rl_cfg["starts"]:
        n_past = 1 if start == "one_frame" else int(wm.num_hist)
        for h in rl_cfg["horizons"]:
            key = f"{start}/h{h}"
            if h < n_past:
                out["results"][key] = {"skipped": f"horizon {h} < {n_past} start frames"}
                continue
            eligible = [i for i in range(n_val) if val_d.get_seq_length(i) >= h * frameskip + 1]
            acc = {k: [] for k in ("mse_pred", "mse_copy")}
            err = {name: [] for name in ("pred_h", "real_h", "real_0")}
            for b0 in range(0, len(eligible), batch_size):
                ids = eligible[b0:b0 + batch_size]
                vis, pro, act, st = [], [], [], []
                for i in ids:
                    obs, _, state, _ = val_d.get_frames(i, list(range(0, h * frameskip + 1, frameskip)))
                    vis.append(obs["visual"]); pro.append(obs["proprio"]); st.append(state[:, :5].float())
                    act.append(rearrange(val_d.actions[i, :h * frameskip], "(h f) d -> h (f d)", f=frameskip))
                obs_all = {"visual": torch.stack(vis).to(device), "proprio": torch.stack(pro).float().to(device)}
                actions = torch.stack(act).to(device)
                real = wm.encode_obs(obs_all)["visual"]
                obs_0 = {k_: v[:, :n_past] for k_, v in obs_all.items()}
                z_obses, _ = wm.rollout(obs_0, actions)
                pred = z_obses["visual"]
                if pred.shape[1] != h + 1:
                    raise RuntimeError(f"rollout gave {pred.shape[1]} frames, expected {h + 1}")
                st = torch.stack(st)
                acc["mse_pred"] += ((pred[:, h] - real[:, h]) ** 2).mean(dim=(1, 2)).cpu().tolist()
                acc["mse_copy"] += ((real[:, 0] - real[:, h]) ** 2).mean(dim=(1, 2)).cpu().tolist()
                for name, z, truth in (("pred_h", pred[:, h], st[:, h]), ("real_h", real[:, h], st[:, h]),
                                       ("real_0", real[:, 0], st[:, 0])):
                    err[name].append((probe.predict(pool_patches(z, grid)), truth))
            n_eps = len(eligible)
            if n_eps == 0:
                out["results"][key] = {"n_episodes": 0}
                continue
            res: Dict[str, Any] = {"n_episodes": n_eps, "n_val_episodes": n_val}
            for name, items in err.items():
                res[f"probe_{name}"] = push_t_errors(torch.cat([p for p, _ in items]), torch.cat([t for _, t in items]))
            mp, mc = float(np.mean(acc["mse_pred"])), float(np.mean(acc["mse_copy"]))
            res["latent"] = {"mse_pred_mean": mp, "mse_copy_start_mean": mc,
                             "relative_error_ratio_of_means": mp / mc if mc > 0 else None,
                             "relative_error_median_per_episode": float(np.median(
                                 np.asarray(acc["mse_pred"]) / np.maximum(np.asarray(acc["mse_copy"]), 1e-12)))}
            out["results"][key] = res
    return jsonable(out)


# ---------------------------------------------------------------------------------------------- pairs


class _NullWM(torch.nn.Module):
    """PlanWorkspace samples the pairs in ``__init__`` and only needs ``next(wm.parameters()).device`` there."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))


def generate_pairs(bench: Thread0Benchmark, plan_spec: Dict[str, Any], seed: int, n_evals: int, goal_h: int,
                   target: Path, work_dir: Path, root: Path) -> Dict[str, Any]:
    """Samples ``n_evals`` start / goal pairs the way thread0 does (``PlanWorkspace.prepare_targets``, goal_source
    ``dset``, ``plan.seed(seed)`` first, the validation trajectories) and stores thread0's ``plan_targets.pkl`` as
    ``target``. That is what 024's first planning run did (``Thread0Benchmark.plan`` copied ``plan_targets.pkl`` to
    ``plan_pairs.pkl``). No model, no planning. Never overwrites ``target``."""
    import gym
    import plan as thread0_plan
    from .benchmarks import pair_count, working_dir

    use_thread0(bench.thread0)
    if Path(target).exists():
        raise FileExistsError(f"{target} exists: pairs are never regenerated")
    base_spec = {k: v for k, v in plan_spec.items() if k in ("base", "planner", "overrides")}
    protocol = plan_protocol(bench.thread0, base_spec)
    protocol.update(seed=int(seed), n_evals=int(n_evals), goal_H=int(goal_h), goal_source="dset")
    protocol["planner"] = arm_planner("default", plan_spec, root)
    protocol["objective"]["alpha"] = 0
    env_spec = bench.spec["env"]
    _, trajectories = bench._load(4, need=("valid",))

    def make():
        return gym.make(env_spec["name"], **env_spec.get("kwargs", {}))

    if env_spec.get("vector", "subproc") == "serial":
        from env.serial_vector_env import SerialVectorEnv

        envs = SerialVectorEnv([make() for _ in range(n_evals)])
    else:
        from env.venv import SubprocVectorEnv

        envs = SubprocVectorEnv([make for _ in range(n_evals)])
    try:
        with working_dir(work_dir):
            thread0_plan.seed(int(seed))
            thread0_plan.PlanWorkspace(cfg_dict=protocol, wm=_NullWM(), dset=trajectories["valid"], env=envs,
                                       env_name=env_spec["name"], frameskip=bench.spec["frameskip"], wandb_run=None)
    finally:
        getattr(envs, "close", lambda: None)()
    produced = Path(work_dir) / "plan_targets.pkl"
    if pair_count(produced) != n_evals:
        raise RuntimeError(f"{produced} has {pair_count(produced)} pairs, expected {n_evals}")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil_copy(produced, tmp)
    tmp.replace(target)
    val = trajectories["valid"]
    lengths = [int(val.get_seq_length(i)) for i in range(len(val))]
    return {"n_valid_trajectories": len(lengths),
            "valid_seq_lengths_sha256": hashlib_sha256(json.dumps(lengths).encode()),
            "data_path": str(getattr(val, "data_path", ""))}


def shutil_copy(a, b):
    import shutil

    shutil.copyfile(a, b)


def hashlib_sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def stage_pairs(bench: Thread0Benchmark, cfg: Dict[str, Any], p: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """The ``pairs`` unit: evaluation pairs (planning seed / n_evals / goal_H from ``datasets.pusht.plan.overrides``)
    and search pairs (``pairs.search``) when their files do not exist; existing files are only recorded."""
    from .experiment import _git

    plan_spec = cfg["datasets"]["pusht"]["plan"]
    o = plan_spec["overrides"]
    pcfg = cfg.get("pairs") or {}
    targets = {"eval": (p["pairs"], int(o["seed"]), int(o["n_evals"]), int(o["goal_H"]))}
    if pcfg.get("search"):
        s = pcfg["search"]
        targets["search"] = (p["pairs_search"], int(s["seed"]), int(s["n_evals"]), int(s.get("goal_H", o["goal_H"])))
    result: Dict[str, Any] = {"generate_enabled": bool(pcfg.get("generate", True))}
    revision = {"repo": _git(root, root / "lehami", root / "experiments" / cfg["name"].replace("_smoke", "")),
                "thread0": _git(bench.thread0)}
    for name, (target, seed, n, goal_h) in targets.items():
        entry: Dict[str, Any] = {"file": str(target), "seed": seed, "n_evals": n, "goal_H": goal_h,
                                 "goal_source": "dset", "sampling": "thread0 PlanWorkspace.prepare_targets (validation trajectories)"}
        if Path(target).is_file():
            entry.update(generated=False, note="the file existed and was not regenerated; its provenance is not recorded here")
        elif not pcfg.get("generate", True):
            raise FileNotFoundError(f"{target} is missing and pairs.generate is false")
        else:
            work = p["dir"] / f"pairs_{name}_work"
            entry.update(generated=True, code_revision=revision, **generate_pairs(bench, plan_spec, seed, n, goal_h, Path(target), work, root))
            Path(str(target) + ".meta.json").write_text(json.dumps(jsonable(entry), indent=2))
        from .benchmarks import pair_count

        entry.update(sha256=file_sha256(target), n_pairs=pair_count(target))
        if entry["n_pairs"] != n:
            raise RuntimeError(f"{target} has {entry['n_pairs']} pairs, the config says {n}")
        result[name] = entry
    return result
