"""Evaluation metrics for the LeHami world model: rollout error, collapse, latent MPC."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def synchronize_planning_device(device: torch.device) -> None:
    """Wait for the planner's CUDA device, not the process's current default device."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cos_dist(pred: Tensor, target: Tensor) -> float:
    return float((1.0 - F.cosine_similarity(pred, target, dim=-1)).mean())


@torch.no_grad()
def compute_rollout_metrics(
    z_k_pred: Tensor,
    z_v_pred: Tensor,
    z_k_tgt: Tensor,
    z_v_tgt: Tensor,
    horizons: Sequence[int] = (1, 2, 4, 8),
    z_k_init: Optional[Tensor] = None,
    z_v_init: Optional[Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Horizon-wise error of a rollout ``(B, T, N, D)`` against target tokens.

    For each stream (``zv``, ``zk`` and ``state`` = all tokens of both) and each horizon
    ``h <= T`` this reports ``{stream}_mse_h{h}`` and ``{stream}_cos_dist_h{h}`` (one minus
    the per-token cosine similarity). ``{stream}_error_growth_ratio`` is the MSE at the
    longest evaluated horizon divided by the MSE at the shortest one.

    When the initial tokens ``(B, N, D)`` are given, ``{stream}_persistence_mse_h{h}`` is the
    error of predicting "no change", the reference a learned predictor has to beat.
    """
    steps = z_v_pred.shape[1]
    valid = sorted({int(h) for h in horizons if 1 <= int(h) <= steps})
    if not valid:
        raise ValueError(f"no horizon in {list(horizons)} fits a rollout of {steps} steps")

    streams = {
        "zv": (z_v_pred, z_v_tgt, z_v_init),
        "zk": (z_k_pred, z_k_tgt, z_k_init),
        "state": (
            torch.cat([z_k_pred, z_v_pred], dim=2),
            torch.cat([z_k_tgt, z_v_tgt], dim=2),
            None if z_k_init is None or z_v_init is None else torch.cat([z_k_init, z_v_init], dim=1),
        ),
    }
    out: Dict[str, float] = {}
    for name, (pred, target, init) in streams.items():
        pred, target = pred.float(), target.float()
        mse = {}
        for h in valid:
            mse[h] = float(F.mse_loss(pred[:, h - 1], target[:, h - 1]))
            out[f"{name}_mse_h{h}"] = mse[h]
            out[f"{name}_cos_dist_h{h}"] = _cos_dist(pred[:, h - 1], target[:, h - 1])
            if init is not None:
                out[f"{name}_persistence_mse_h{h}"] = float(F.mse_loss(init.float(), target[:, h - 1]))
        out[f"{name}_error_growth_ratio"] = mse[valid[-1]] / max(mse[valid[0]], eps)
    out["growth_short_horizon"] = float(valid[0])
    out["growth_long_horizon"] = float(valid[-1])
    return out


def _subsample(x: Tensor, max_samples: int) -> Tensor:
    if x.shape[0] <= max_samples:
        return x
    idx = torch.linspace(0, x.shape[0] - 1, max_samples).long()
    return x[idx]


def _embedding_stats(x: Tensor, prefix: str, dead_var_threshold: float, uniformity_t: float) -> Dict[str, float]:
    """Collapse statistics of one embedding per sample, ``(B, F)``."""
    x = x.double()
    n, num_features = x.shape
    centered = x - x.mean(dim=0)
    singular = torch.linalg.svdvals(centered)
    total = singular.sum()
    if total <= 1e-12:
        eff_rank = 0.0
    else:
        p = singular / total
        eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    var = centered.pow(2).sum(dim=0) / (n - 1)

    normed = F.normalize(x, dim=-1)
    sim = normed @ normed.T
    off_diag = ~torch.eye(n, dtype=torch.bool, device=x.device)
    sq_dist = (2.0 - 2.0 * sim).clamp_min(0.0)[off_diag]
    return {
        f"{prefix}_eff_rank": eff_rank,
        f"{prefix}_eff_rank_ratio": eff_rank / min(n - 1, num_features),
        f"{prefix}_var_mean": float(var.mean()),
        f"{prefix}_var_min": float(var.min()),
        f"{prefix}_var_max": float(var.max()),
        f"{prefix}_dead_dim_ratio": float((var < dead_var_threshold).double().mean()),
        f"{prefix}_mean_pairwise_cos": float(sim[off_diag].mean()),
        f"{prefix}_uniformity": float(torch.log(torch.exp(-uniformity_t * sq_dist).mean())),
    }


def _mean_pairwise_dist(x: Tensor) -> float:
    n = x.shape[0]
    dist = torch.cdist(x, x)
    return float(dist.sum() / (n * (n - 1)))


def _rollout_stability(seq: Tensor, prefix: str) -> Dict[str, float]:
    seq = seq.double()
    norm = seq.norm(dim=-1).mean(dim=(0, 2))
    first, last = seq[:, 0].flatten(1), seq[:, -1].flatten(1)
    dist_first, dist_last = _mean_pairwise_dist(first), _mean_pairwise_dist(last)
    return {
        f"{prefix}_rollout_norm_first": float(norm[0]),
        f"{prefix}_rollout_norm_last": float(norm[-1]),
        f"{prefix}_rollout_norm_ratio": float(norm[-1] / norm[0].clamp_min(1e-12)),
        f"{prefix}_rollout_pairdist_first": dist_first,
        f"{prefix}_rollout_pairdist_last": dist_last,
        f"{prefix}_rollout_pairdist_ratio": dist_last / max(dist_first, 1e-12),
        f"{prefix}_rollout_all_finite": float(torch.isfinite(seq).all()),
    }


@torch.no_grad()
def compute_collapse_metrics(
    z_k: Tensor,
    z_v: Tensor,
    z_k_rollout: Optional[Tensor] = None,
    z_v_rollout: Optional[Tensor] = None,
    dead_var_threshold: float = 1e-4,
    uniformity_t: float = 2.0,
    max_samples: int = 2048,
) -> Dict[str, float]:
    """Representation-collapse diagnostics for tokens ``(B, N, D)`` of ``B >= 2`` samples.

    Each sample is flattened to one vector; ``zk``, ``zv`` and ``state`` (both concatenated)
    are reported separately:

    * ``eff_rank``: exponential of the entropy of the normalised singular values of the
      centred sample matrix (0 when all samples are identical); ``eff_rank_ratio`` divides
      by the largest possible rank ``min(B - 1, N * D)``.
    * ``var_mean`` / ``var_min`` / ``var_max``: per-dimension variance across samples;
      ``dead_dim_ratio`` is the share of dimensions with variance below ``dead_var_threshold``.
    * ``mean_pairwise_cos``: mean cosine similarity between different samples (1 = collapsed).
    * ``uniformity``: ``log E exp(-t * ||x_i - x_j||^2)`` on the unit sphere (0 = collapsed,
      more negative = more spread out).

    With rollouts ``(B, T, N, D)`` it adds, per stream, the last-to-first ratio of the mean
    token norm (blow-up or decay) and of the mean pairwise distance between samples
    (rollouts of different samples converging to one point), plus a finiteness flag.
    """
    if z_k.shape[0] < 2:
        raise ValueError("collapse metrics need at least 2 samples")
    z_k, z_v = _subsample(z_k, max_samples), _subsample(z_v, max_samples)
    flat_k, flat_v = z_k.flatten(1), z_v.flatten(1)
    out: Dict[str, float] = {}
    for prefix, x in (("zk", flat_k), ("zv", flat_v), ("state", torch.cat([flat_k, flat_v], dim=1))):
        out.update(_embedding_stats(x, prefix, dead_var_threshold, uniformity_t))
    for prefix, seq in (("zk", z_k_rollout), ("zv", z_v_rollout)):
        if seq is not None:
            out.update(_rollout_stability(_subsample(seq, max_samples), prefix))
    return out


def _goal_cost(
    z_k_seq: Tensor, z_v_seq: Tensor, z_k_goal: Tensor, z_v_goal: Tensor, k_weight: float, v_weight: float
) -> Tensor:
    """Weighted mean squared distance to the goal state at every rollout step, ``(B, H)``."""
    err_k = (z_k_seq - z_k_goal.unsqueeze(1)).pow(2).flatten(2)
    err_v = (z_v_seq - z_v_goal.unsqueeze(1)).pow(2).flatten(2)
    weighted = k_weight * err_k.sum(dim=-1) + v_weight * err_v.sum(dim=-1)
    return weighted / (k_weight * err_k.shape[-1] + v_weight * err_v.shape[-1])


def _sample(sampler, shape: Tuple[int, ...], like: Tensor, generator: Optional[torch.Generator]) -> Tensor:
    """Draws with ``torch.randn`` / ``torch.rand`` on the generator's device, then moves to ``like``."""
    if generator is None:
        return sampler(shape, device=like.device, dtype=like.dtype)
    return sampler(shape, generator=generator, device=generator.device, dtype=like.dtype).to(like.device)


@torch.no_grad()
def cem_mpc_plan(
    model,
    z_k_init: Tensor,
    z_v_init: Tensor,
    z_k_goal: Tensor,
    z_v_goal: Tensor,
    horizon: int,
    action_dim: int,
    num_samples: int = 64,
    num_iters: int = 3,
    num_elites: Optional[int] = None,
    init_std: float = 0.5,
    min_std: float = 0.05,
    action_low: float = -1.0,
    action_high: float = 1.0,
    path_weight: float = 0.1,
    action_penalty: float = 1e-3,
    k_weight: float = 1.0,
    v_weight: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Cross-Entropy Method over ``model.rollout``, vectorised over batch and samples.

    Cost of an action sequence = goal distance of the final state + ``path_weight`` times
    the mean goal distance along the path + ``action_penalty`` times the mean squared action.

    The current mean is always one of the candidates, and the first mean is the zero
    sequence, so the returned plan never has a higher model cost than taking no action.

    Returns the lowest-cost sequence found, ``(B, horizon, action_dim)``, and a dict with its
    ``cost`` ``(B,)`` and the final sampling ``mean`` and ``std``.
    """
    batch = z_k_init.shape[0]
    num_elites = min(num_samples, num_elites or max(2, num_samples // 8))
    tiled = [x.repeat_interleave(num_samples, dim=0) for x in (z_k_init, z_v_init, z_k_goal, z_v_goal)]

    mean = z_k_init.new_zeros(batch, horizon, action_dim)
    std = torch.full_like(mean, init_std)
    best_actions = mean.clone()
    best_cost = z_k_init.new_full((batch,), math.inf)
    for _ in range(num_iters):
        noise = _sample(torch.randn, (batch, num_samples, horizon, action_dim), mean, generator)
        candidates = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(action_low, action_high)
        candidates[:, 0] = mean
        flat = candidates.flatten(0, 1)
        z_k_seq, z_v_seq = model.rollout(tiled[0], tiled[1], flat)
        step_cost = _goal_cost(z_k_seq, z_v_seq, tiled[2], tiled[3], k_weight, v_weight)
        cost = step_cost[:, -1] + path_weight * step_cost.mean(dim=1) + action_penalty * flat.pow(2).mean(dim=(1, 2))
        cost = torch.nan_to_num(cost.view(batch, num_samples), nan=math.inf)

        elite_cost, elite_idx = cost.topk(num_elites, dim=1, largest=False)
        elites = candidates.gather(1, elite_idx[:, :, None, None].expand(-1, -1, horizon, action_dim))
        mean = elites.mean(dim=1)
        if num_elites > 1:
            std = elites.std(dim=1).clamp_min(min_std)
        improved = elite_cost[:, 0] < best_cost
        best_cost = torch.where(improved, elite_cost[:, 0], best_cost)
        best_actions = torch.where(improved[:, None, None], elites[:, 0], best_actions)
    return best_actions, {"cost": best_cost, "mean": mean, "std": std}


def _terminal_goal_mse(model, z_k0, z_v0, actions, z_k_goal, z_v_goal, k_weight, v_weight) -> Tensor:
    z_k_seq, z_v_seq = model.rollout(z_k0, z_v0, actions)
    return _goal_cost(z_k_seq[:, -1:], z_v_seq[:, -1:], z_k_goal, z_v_goal, k_weight, v_weight)[:, 0]


@torch.no_grad()
def evaluate_mpc_suite(
    model,
    batches: Iterable[Dict[str, Tensor]],
    horizon: int,
    planner: str = "cem",
    num_samples: int = 64,
    num_iters: int = 3,
    num_random: int = 8,
    action_low: float = -1.0,
    action_high: float = 1.0,
    path_weight: float = 0.1,
    action_penalty: float = 1e-3,
    k_weight: float = 1.0,
    v_weight: float = 1.0,
    success_ratio: float = 0.5,
    success_threshold: Optional[float] = None,
    max_batches: Optional[int] = None,
    env_fn: Optional[Callable[[Dict[str, Tensor], int, Tensor], Dict[str, Tensor]]] = None,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
    episode_planning_ms: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Goal-reaching planning on dataset trajectories.

    For each trajectory the start state comes from its first ``T_in`` frames and the goal is
    the state ``horizon`` steps later, so the trajectory's own actions are one solution.
    ``planner`` is ``"cem"`` or ``"shooting"`` (one CEM iteration, i.e. best of
    ``num_samples`` random sequences); its tag prefixes the planner metrics.

    In-model metrics: the goal MSE is the model's own prediction of the final state, so
    they show what the planner extracts from the model, not whether the plan works.

    * ``mpc_{planner}_goal_mse`` and the same for ``zero_action``, ``random_action`` (mean of
      ``num_random`` uniform sequences) and ``true_action`` (the dataset's actions).
    * ``mpc_{planner}_success_rate``: share of trajectories whose planned goal MSE is below
      ``success_threshold`` if given, else below ``success_ratio`` times their zero-action
      goal MSE.
    * ``mpc_planning_ms_per_batch``: mean synchronized wall time of one planner call.
    * ``mpc_planning_amortized_ms_per_episode``: sum of batch times divided by the
      number of trajectories, not individual episode wall-clock latency.
    * If supplied, ``episode_planning_ms`` is extended in batch order with each call's
      elapsed time divided by its batch size. Each trajectory is planned once.

    Executed metrics, only with ``env_fn``: ``env_fn(batch, t0, actions)`` executes ``actions``
    ``(B, horizon, A)`` from the true state at frame ``t0`` and returns ``"obs"`` for frames
    ``t0 .. t0 + horizon`` (and optionally ``"pos"``). The resulting final window is encoded
    and compared with the goal as ``mpc_env_{name}_goal_mse``; with positions,
    ``mpc_env_{name}_pos_err`` is the mean distance to the goal positions.
    """
    if planner not in ("cem", "shooting"):
        raise ValueError(f"planner must be 'cem' or 'shooting', got {planner!r}")
    device = device or next(model.parameters()).device
    t_in = model.history
    iters = num_iters if planner == "cem" else 1
    names = (planner, "zero_action", "random_action", "true_action")
    sums: Dict[str, float] = {}
    episodes, successes, plan_seconds, num_batches = 0, 0.0, 0.0, 0

    for batch_idx, batch in enumerate(batches):
        if max_batches is not None and batch_idx >= max_batches:
            break
        obs, actions = batch["obs"].to(device), batch["actions"].to(device)
        if obs.shape[1] < t_in + horizon:
            raise ValueError(f"need {t_in + horizon} frames for horizon {horizon}, got {obs.shape[1]}")
        z_k0, z_v0 = model.encode_tokens(obs[:, :t_in])
        z_k_goal, z_v_goal = model.encode_tokens(obs[:, horizon : horizon + t_in])
        size, action_dim = obs.shape[0], actions.shape[-1]

        synchronize_planning_device(device)
        start = time.perf_counter()
        plan, _ = cem_mpc_plan(
            model, z_k0, z_v0, z_k_goal, z_v_goal, horizon, action_dim,
            num_samples=num_samples, num_iters=iters, action_low=action_low, action_high=action_high,
            path_weight=path_weight, action_penalty=action_penalty, k_weight=k_weight, v_weight=v_weight,
            generator=generator,
        )
        synchronize_planning_device(device)
        elapsed = time.perf_counter() - start
        plan_seconds += elapsed
        if episode_planning_ms is not None:
            episode_planning_ms.extend([1000.0 * elapsed / size] * size)

        unit = _sample(torch.rand, (size, num_random, horizon, action_dim), plan, generator)
        random_actions = action_low + (action_high - action_low) * unit
        sequences = {
            planner: plan,
            "zero_action": torch.zeros_like(plan),
            "true_action": actions[:, t_in - 1 : t_in - 1 + horizon],
        }
        goal = (z_k_goal, z_v_goal, k_weight, v_weight)
        mse = {name: _terminal_goal_mse(model, z_k0, z_v0, seq, *goal) for name, seq in sequences.items()}
        mse["random_action"] = _terminal_goal_mse(
            model,
            z_k0.repeat_interleave(num_random, dim=0),
            z_v0.repeat_interleave(num_random, dim=0),
            random_actions.flatten(0, 1),
            z_k_goal.repeat_interleave(num_random, dim=0),
            z_v_goal.repeat_interleave(num_random, dim=0),
            k_weight,
            v_weight,
        ).view(size, num_random).mean(dim=1)
        for name in names:
            sums[f"mpc_{name}_goal_mse"] = sums.get(f"mpc_{name}_goal_mse", 0.0) + float(mse[name].sum())
        limit = success_threshold if success_threshold is not None else success_ratio * mse["zero_action"]
        successes += float((mse[planner] < limit).sum())

        if env_fn is not None:
            sequences["random_action"] = random_actions[:, 0]
            for name in names:
                executed = env_fn(batch, t_in - 1, sequences[name].cpu())
                frames = torch.cat([obs[:, : t_in - 1], executed["obs"].to(obs)], dim=1)
                z_k_end, z_v_end = model.encode_tokens(frames[:, -t_in:])
                env_mse = _goal_cost(z_k_end[:, None], z_v_end[:, None], *goal)[:, 0]
                key = f"mpc_env_{name}_goal_mse"
                sums[key] = sums.get(key, 0.0) + float(env_mse.sum())
                if "pos" in executed and "pos" in batch:
                    goal_pos = batch["pos"][:, t_in - 1 + horizon].to(executed["pos"])
                    pos_err = (executed["pos"][:, -1] - goal_pos).norm(dim=-1).mean(dim=-1)
                    key = f"mpc_env_{name}_pos_err"
                    sums[key] = sums.get(key, 0.0) + float(pos_err.sum())

        episodes += size
        num_batches += 1

    if episodes == 0:
        raise ValueError("no batches to evaluate")
    out = {key: value / episodes for key, value in sums.items()}
    out[f"mpc_{planner}_success_rate"] = successes / episodes
    out["mpc_planning_ms_per_batch"] = 1000.0 * plan_seconds / num_batches
    out["mpc_planning_amortized_ms_per_episode"] = 1000.0 * plan_seconds / episodes
    out["mpc_num_episodes"] = float(episodes)
    out["mpc_horizon"] = float(horizon)
    return out
