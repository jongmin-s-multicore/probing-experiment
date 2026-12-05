"""Planning, efficiency and long open-loop rollout of a LeHami model on Push-T (experiments 031-037).

``Thread0Arms`` is the real-data backend (needs thread0 and a simulator; not importable without them at run time). The
CPU fixture with the same three methods is ``pusht_protocol.SyntheticArmsBenchmark``. Both return what the runners
store; ``rollout_long_core`` is shared and works on a ``provider`` (``Thread0Provider`` or ``SyntheticRolloutProvider``).

Interface of a backend
* ``plan_arm(model, planner, pairs_file, out_dir, device, alpha, seed, n_evals)``: thread0's ``PlanWorkspace`` on the
  pairs of ``pairs_file`` with the ``planner`` dict (``pusht_protocol.setting_planner``); per-pair ``episodes.success``.
* ``efficiency(model, planner, pairs_file, eff_cfg, device, alpha, seed, pair_index)``: spec 4.4, one CEM call.
* ``rollout_long(model, rl_cfg, device)``: spec 4.5.
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .benchmarks import (PlanningAdapter, Thread0Benchmark, deep_merge, file_sha256, jsonable, pair_count,
                         plan_protocol, run_planning, use_thread0)
from .eval_metrics import synchronize_planning_device
from .pusht_protocol import model_tokens, planner_setting
from .ridge_probe import fit_ridge, push_t_errors, push_t_targets


# ------------------------------------------------------------------------------------------------ rollout_long


def _stack(items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


@torch.no_grad()
def rollout_long_core(adapter: PlanningAdapter, model, provider, rl_cfg: Dict[str, Any], device,
                      batch_size: int = 8, fit_chunk: int = 64) -> Dict[str, Any]:
    """Spec 4.5 for a LeHami model (``adapter`` = ``PlanningAdapter(model)``).

    The latent that is compared is the whole state, ``[Z_V tokens, Z_K tokens]`` flattened. Main metric: a ridge probe
    fitted on real states of the train split (each extracted from ``history`` consecutive frames, as the planner and the
    rollout do) reads the simulator state from a latent; its error on the predicted latent at step h, next to the probe
    error of the real latent at step h and at step 0. Secondary: ``MSE(pred_h, real_h) / MSE(real_0, real_h)`` (ratio of
    means; ``z_v``, ``z_k`` and both). ``one_frame`` starts from frame 0; ``history`` from its first ``model.history``
    frames. In both, the actions are all h real actions from frame 0 (the adapter drops the first ``history - 1``), so
    the prediction is for the frame h steps after frame 0."""
    probe_cfg = rl_cfg["probe"]
    history = int(model.history)

    def feats(states: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([states["visual"].flatten(2), states["proprio"].flatten(2)], dim=-1).float()

    def on(obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {key: value.to(device) for key, value in obs.items()}

    t0 = time.time()
    rng = np.random.RandomState(int(probe_cfg["seed"]))
    obs_fit, state_fit = provider.fit_windows(rng, int(probe_cfg["max_fit_frames"]), history)
    x = torch.cat([feats(adapter.encode_obs(on({k: v[i:i + fit_chunk] for k, v in obs_fit.items()})))[:, -1].cpu()
                   for i in range(0, len(state_fit), fit_chunk)])
    probe = fit_ridge(x, provider.targets(state_fit), probe_cfg["ridge_alphas"], seed=int(probe_cfg["seed"]),
                      device=device)
    out: Dict[str, Any] = {
        "probe": {"n_fit_frames": int(x.shape[0]), "feature_dim": int(x.shape[1]), "alpha": probe.alpha,
                  "holdout_mse_by_alpha": {str(a): v for a, v in probe.holdout_mse.items()},
                  "targets": probe_cfg["targets"], "fit_split": probe_cfg["fit_split"],
                  "feature": "[Z_V tokens, Z_K tokens] flattened, state of the last of `history` real frames",
                  "fit_seconds": time.time() - t0},
        "history": history, "weights_used": getattr(model, "weights_used", None), "results": {},
    }
    n_val = provider.n_val
    for start in rl_cfg["starts"]:
        n_past = 1 if start == "one_frame" else history
        for h in rl_cfg["horizons"]:
            key = f"{start}/h{h}"
            if h < n_past:
                out["results"][key] = {"skipped": f"horizon {h} < {n_past} start frames"}
                continue
            ids = provider.val_ids(h)
            err: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {"pred_h": [], "real_h": [], "real_0": []}
            acc: Dict[str, List[float]] = {f"{name}_{kind}": [] for name in ("z_v", "z_k", "both")
                                           for kind in ("pred", "copy")}
            for b0 in range(0, len(ids), batch_size):
                items = [provider.val_item(i, h) for i in ids[b0:b0 + batch_size]]
                obs_all = on(_stack([it[0] for it in items]))
                actions = torch.stack([it[1] for it in items]).float().to(device)
                truth = torch.stack([it[2] for it in items]).float()
                real_states = adapter.encode_obs(obs_all)
                pred_states, _ = adapter.rollout({k: v[:, :n_past] for k, v in obs_all.items()}, actions)
                if pred_states["visual"].shape[1] != h + 1:
                    raise RuntimeError(f"rollout gave {pred_states['visual'].shape[1]} frames, expected {h + 1}")
                for name, sk in (("z_v", "visual"), ("z_k", "proprio")):
                    acc[f"{name}_pred"] += ((pred_states[sk][:, h] - real_states[sk][:, h]) ** 2).mean(dim=(1, 2)).cpu().tolist()
                    acc[f"{name}_copy"] += ((real_states[sk][:, 0] - real_states[sk][:, h]) ** 2).mean(dim=(1, 2)).cpu().tolist()
                real_f, pred_f = feats(real_states), feats(pred_states)
                acc["both_pred"] += ((pred_f[:, h] - real_f[:, h]) ** 2).mean(dim=1).cpu().tolist()
                acc["both_copy"] += ((real_f[:, 0] - real_f[:, h]) ** 2).mean(dim=1).cpu().tolist()
                for name, z, true in (("pred_h", pred_f[:, h], truth[:, h]), ("real_h", real_f[:, h], truth[:, h]),
                                      ("real_0", real_f[:, 0], truth[:, 0])):
                    err[name].append((probe.predict(z), true))
            if not ids:
                out["results"][key] = {"n_episodes": 0, "n_val_episodes": n_val}
                continue
            res: Dict[str, Any] = {"n_episodes": len(ids), "n_val_episodes": n_val}
            for name, pairs in err.items():
                res[f"probe_{name}"] = provider.errors(torch.cat([p for p, _ in pairs]), torch.cat([t for _, t in pairs]))
            latent = {}
            for name in ("z_v", "z_k", "both"):
                mp, mc = float(np.mean(acc[f"{name}_pred"])), float(np.mean(acc[f"{name}_copy"]))
                latent[name] = {"mse_pred_mean": mp, "mse_copy_start_mean": mc,
                                "relative_error_ratio_of_means": mp / mc if mc > 0 else None}
            res["latent"] = latent
            out["results"][key] = res
    return jsonable(out)


class Thread0Provider:
    """Train / validation trajectories of thread0 (``bench._load(...)[1]``) for ``rollout_long_core``."""

    def __init__(self, trajectories: Dict[str, Any], frameskip: int):
        self.train, self.val, self.frameskip = trajectories["train"], trajectories["valid"], int(frameskip)
        self.n_val = len(self.val)

    def fit_windows(self, rng: np.random.RandomState, max_frames: int, history: int, per_episode: int = 20):
        fs, obs, states, total = self.frameskip, [], [], 0
        span = (history - 1) * fs
        for ep in rng.permutation(len(self.train)):
            length = self.train.get_seq_length(int(ep))
            if length <= span:
                continue
            starts = np.sort(rng.choice(length - span, size=min(per_episode, length - span), replace=False))
            for s in starts.tolist():
                o, _, state, _ = self.train.get_frames(int(ep), [s + j * fs for j in range(history)])
                obs.append(o)
                states.append(state[-1, :5].float())
            total += len(starts)
            if total >= max_frames:
                break
        obs = _stack([{"visual": o["visual"], "proprio": o["proprio"].float()} for o in obs[:max_frames]])
        return obs, torch.stack(states[:max_frames])

    @staticmethod
    def targets(state: torch.Tensor) -> torch.Tensor:
        return push_t_targets(state)

    @staticmethod
    def errors(pred: torch.Tensor, truth: torch.Tensor) -> Dict[str, float]:
        return push_t_errors(pred, truth)

    def val_ids(self, h: int) -> List[int]:
        return [i for i in range(self.n_val) if self.val.get_seq_length(i) >= h * self.frameskip + 1]

    def val_item(self, i: int, h: int):
        fs = self.frameskip
        obs, _, state, _ = self.val.get_frames(i, list(range(0, h * fs + 1, fs)))
        act = self.val.actions[i, :h * fs]
        return ({"visual": obs["visual"], "proprio": obs["proprio"].float()}, act.reshape(h, -1).float(),
                state[:, :5].float())


class SyntheticRolloutProvider:
    """``SyntheticProprioDataset`` splits (selftest). The 'state' is the positions of all discs; the probe target is
    disc 0."""

    def __init__(self, train_ds, val_ds):
        self.train, self.val = train_ds, val_ds
        self.n_val = len(val_ds)

    def fit_windows(self, rng, max_frames: int, history: int, per_episode: int = 4):
        obs, states = [], []
        for idx in rng.permutation(len(self.train)):
            item = self.train[int(idx)]
            length = item["obs"].shape[0]
            for s in rng.choice(length - history + 1, size=min(per_episode, length - history + 1), replace=False).tolist():
                obs.append({"visual": item["obs"][s:s + history], "proprio": item["proprio"][s:s + history]})
                states.append(item["pos"][s + history - 1].reshape(-1))
            if len(obs) >= max_frames:
                break
        return _stack(obs[:max_frames]), torch.stack(states[:max_frames]).float()

    @staticmethod
    def targets(state: torch.Tensor) -> torch.Tensor:
        return state[:, :2]

    @staticmethod
    def errors(pred: torch.Tensor, truth: torch.Tensor) -> Dict[str, float]:
        return {"disc0_rmse": float((pred - truth[:, :2]).pow(2).mean().sqrt())}

    def val_ids(self, h: int) -> List[int]:
        return [i for i in range(self.n_val) if self.val.seq_len - 1 >= h]

    def val_item(self, i: int, h: int):
        item = self.val[i]
        return ({"visual": item["obs"][:h + 1], "proprio": item["proprio"][:h + 1]}, item["actions"][:h],
                item["pos"][:h + 1].reshape(h + 1, -1))


# ------------------------------------------------------------------------------------------------ wallclock selection


def select_wallclock(backend, model, planner_for_s, grid: List[int], eff_cfg: Dict[str, Any], pairs_file: Path,
                     timing_pairs: int, alpha: float, seed: int, device, reference_ms: float) -> Dict[str, Any]:
    """Spec 4.3: the largest S of ``grid`` whose measured planning time (ms per executed action, the median over the plans
    after the first, averaged over the first ``timing_pairs`` pairs) does not exceed ``reference_ms``. Success is never
    looked at. If even the smallest S is above the reference, the smallest is chosen and ``exceeds_reference`` is set."""
    rows = []
    for s in sorted(int(x) for x in grid):
        planner = planner_for_s(s)
        per_pair = [backend.efficiency(model, planner, pairs_file, eff_cfg, device, alpha, seed, pair_index=i)
                    for i in range(timing_pairs)]
        rows.append({"num_samples": s, "topk": planner["sub_planner"]["topk"],
                     "total_ms_per_action_by_pair": [r["total_ms_per_action_median"] for r in per_pair],
                     "total_ms_per_action": float(np.mean([r["total_ms_per_action_median"] for r in per_pair])),
                     "wm_rollout_ms_per_action": float(np.mean([r["wm_rollout_ms_per_action_median"] for r in per_pair])),
                     "peak_gpu_memory_allocated_bytes": per_pair[-1].get("peak_gpu_memory_allocated_bytes")})
    ok = [r for r in rows if r["total_ms_per_action"] <= reference_ms]
    chosen = ok[-1] if ok else rows[0]
    return {"num_samples": chosen["num_samples"], "topk": chosen["topk"], "reference_ms_per_action": reference_ms,
            "exceeds_reference": not ok, "measured": rows, "timing_pairs": timing_pairs,
            "rule": "largest S in the grid with measured total ms per executed action <= the reference; success not used"}


# ------------------------------------------------------------------------------------------------ thread0 backend


class Thread0Arms:
    """``plan_arm`` / ``efficiency`` / ``rollout_long`` on real Push-T data. ``bench`` is a ``Thread0Benchmark``."""

    def __init__(self, bench: Thread0Benchmark):
        self.bench = bench

    def load_model(self, checkpoint: Path, device):
        return self.bench.load_model(checkpoint, device)

    def _protocol(self, planner: Dict[str, Any], alpha: float, seed: int, n_evals: int) -> Dict[str, Any]:
        spec = self.bench.spec["plan"]
        base = {k: spec[k] for k in ("base", "planner", "overrides") if k in spec}
        protocol = deep_merge(plan_protocol(self.bench.thread0, base), spec.get("lehami_overrides") or {})
        protocol["planner"] = planner
        protocol["objective"]["alpha"] = alpha
        protocol.update(seed=int(seed), n_evals=int(n_evals))
        return protocol

    def plan_arm(self, model, planner: Dict[str, Any], pairs_file: Path, out_dir: Path, device, alpha: float,
                 seed: int, n_evals: int) -> Dict[str, Any]:
        use_thread0(self.bench.thread0)
        from . import pusht_mpc  # imported here (thread0 is on sys.path) so hydra's _target_ finds it in sys.modules

        pairs_file = Path(pairs_file)
        if not pairs_file.is_file():
            raise FileNotFoundError(f"start/goal pair file not found: {pairs_file} (pairs are never sampled here)")
        if pair_count(pairs_file) != int(n_evals):
            raise ValueError(f"{pairs_file} has {pair_count(pairs_file)} pairs but the run plans {n_evals}")
        protocol = self._protocol(planner, alpha, seed, n_evals)
        cfg = dict(protocol, goal_source="file", goal_file_path=str(pairs_file.resolve()))
        _, trajectories = self.bench._load(model.history + 1, need=("valid",))
        pusht_mpc.LAST.clear()
        result = run_planning(PlanningAdapter(model), trajectories["valid"], self.bench.spec["env"],
                              self.bench.spec["frameskip"], cfg, Path(out_dir))
        return dict(result, protocol=protocol, planner_effective=dict(pusht_mpc.LAST) or None, alpha=alpha,
                    pairs_file=str(pairs_file), pairs_sha256=file_sha256(pairs_file))

    def efficiency(self, model, planner: Dict[str, Any], pairs_file: Path, eff_cfg: Dict[str, Any], device,
                   alpha: float, seed: int, pair_index: int = 0) -> Dict[str, Any]:
        """Spec 4.4 for one planner setting: the CEM call of one MPC replanning on pair ``pair_index`` (no simulator,
        no evaluator, hence no early stop), ``plans`` calls, the first ``discard_first`` dropped, the median of the rest.
        ``total``: observation / goal encoding, rollouts, objective. ``wm_rollout``: the summed time of the model's
        rollout inside it. Both after ``cuda.synchronize``. ms per executed action = call time / k."""
        use_thread0(self.bench.thread0)
        import pickle

        from plan import DummyWandbRun
        from planning.cem import CEMPlanner
        from planning.objectives import create_objective_fn
        from preprocessor import Preprocessor

        sub, k = planner["sub_planner"], int(planner["n_taken_actions"])
        _, trajs = self.bench._load(model.history + 1, need=("valid",))
        dset = trajs["valid"]
        pre = Preprocessor(action_mean=dset.action_mean, action_std=dset.action_std, state_mean=dset.state_mean,
                           state_std=dset.state_std, proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
                           transform=dset.transform)
        adapter = PlanningAdapter(model)
        cem = CEMPlanner(horizon=int(sub["horizon"]), topk=int(sub["topk"]), num_samples=int(sub["num_samples"]),
                         var_scale=sub.get("var_scale", 1), opt_steps=int(sub["opt_steps"]),
                         eval_every=int(sub.get("eval_every", 1)), wm=adapter,
                         action_dim=dset.action_dim * self.bench.spec["frameskip"],
                         objective_fn=create_objective_fn(alpha=alpha, base=2, mode="last"), preprocessor=pre,
                         evaluator=None, wandb_run=DummyWandbRun(), log_filename=None)
        with open(pairs_file, "rb") as handle:
            pairs = pickle.load(handle)
        sel = slice(pair_index, pair_index + 1)
        obs_0 = {key: np.asarray(v)[sel] for key, v in pairs["obs_0"].items()}
        obs_g = {key: np.asarray(v)[sel] for key, v in pairs["obs_g"].items()}
        rollout_seconds = [0.0]
        original = adapter.rollout

        def timed(*args, **kwargs):
            synchronize_planning_device(device)
            t0 = time.perf_counter()
            out = original(*args, **kwargs)
            synchronize_planning_device(device)
            rollout_seconds[0] += time.perf_counter() - t0
            return out

        adapter.rollout = timed
        totals, rolls = [], []
        n_plans, keep = int(eff_cfg["plans"]), int(eff_cfg["discard_first"])
        try:
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for i in range(n_plans):
                torch.manual_seed(int(seed) + i)
                rollout_seconds[0] = 0.0
                synchronize_planning_device(device)
                t0 = time.perf_counter()
                cem.plan(obs_0=obs_0, obs_g=obs_g, actions=None)
                synchronize_planning_device(device)
                totals.append(time.perf_counter() - t0)
                rolls.append(rollout_seconds[0])
            peak = int(torch.cuda.max_memory_allocated(device)) if torch.device(device).type == "cuda" else None
        finally:
            adapter.rollout = original
        if n_plans <= keep:
            raise ValueError("efficiency.plans must be larger than discard_first")
        ms = lambda xs: [1000.0 * x / k for x in xs]  # noqa: E731
        from .dinowm_eval import gpu_info

        return {"executed_actions_per_plan": k, "plans": n_plans, "discarded_first": keep, "episodes": 1,
                "pair_index": int(pair_index), "alpha": alpha, "planner": planner, "setting": planner_setting(planner),
                "total_ms_per_action_median": statistics.median(ms(totals[keep:])),
                "wm_rollout_ms_per_action_median": statistics.median(ms(rolls[keep:])),
                "total_ms_per_action_all": ms(totals), "wm_rollout_ms_per_action_all": ms(rolls),
                "peak_gpu_memory_allocated_bytes": peak, "rollout_tokens": model_tokens(model),
                "weights_used": getattr(model, "weights_used", None), "gpu": gpu_info(),
                "scope": "CEM call only: no simulator, no evaluator (CEMPlanner evaluator=None, so no early stop)"}

    def rollout_long(self, model, rl_cfg: Dict[str, Any], device) -> Dict[str, Any]:
        use_thread0(self.bench.thread0)
        _, trajs = self.bench._load(model.history + 1, need=("train", "valid"))
        return rollout_long_core(PlanningAdapter(model), model, Thread0Provider(trajs, self.bench.spec["frameskip"]),
                                 rl_cfg, device)
