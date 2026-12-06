"""Model-agnostic CEM / MPC for the DMControl experiments (spec 5.2, 5.3) with DINO-WM and LeHami adapters.

One CEM (``CemPlanner``) and one episode loop (``run_episode``) serve both models; a model enters only through an
adapter with three methods:

* ``goal(frame)``                         -> the goal in the model's latent space (one image, no motion)
* ``context(frames, prev_actions)``       -> the encoded observation history, once per replanning
* ``cost(ctx, goal, actions)``            -> ``(S,)`` distance to the goal at the LAST step of ``actions (S, H, A)``

Actions are in environment units ([-1, 1]); an adapter converts them to what its model expects. ``thread0``'s ``MPCPlanner``
is not used (spec 5.2): it replans from scratch every iteration and stops on success.

Episode protocol: ``env.reset(seed=init_seed)``, the whole episode (record steps 250) without stopping; every replanning
gives the model the latest ``obs_history`` frames (the first frame twice at the start) and, for DINO-WM, the actions taken
between them (zeros at the start); the first ``n_taken_actions`` of the plan are executed (one record step = ``action_repeat``
env steps with the same action); with ``warm_start`` the rest of the plan (zero padded) is the next CEM mean. The CEM
generator is seeded from ``plan_seed`` and the init seed only, so both models see the same stream of random numbers.
"""
from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np
import torch

from .dmc_data import normalize_frames


@dataclass
class CemConfig:
    horizon: int = 10
    n_taken_actions: int = 5
    num_samples: int = 300
    topk: int = 30
    opt_steps: int = 10
    warm_start: bool = True
    var_scale: float = 1.0  # initial sigma in environment action units (thread0: var_scale 1 in normalised units)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CemConfig":
        known = {k: d[k] for k in CemConfig.__dataclass_fields__ if k in d}
        return CemConfig(**known)

    def validate(self) -> None:
        if not 1 <= self.n_taken_actions <= self.horizon:
            raise ValueError("n_taken_actions must be in [1, horizon]")
        if not 1 <= self.topk <= self.num_samples:
            raise ValueError("topk must be in [1, num_samples]")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------------------------- CEM


class CemPlanner:
    """Cross-entropy method over action sequences ``(H, A)`` in [-1, 1] (shared by both models)."""

    def __init__(self, adapter, cem: CemConfig, device: torch.device):
        cem.validate()
        self.adapter, self.cem, self.device = adapter, cem, device

    @torch.no_grad()
    def plan(self, ctx, goal, generator: torch.Generator, mu_init: Optional[torch.Tensor] = None) -> torch.Tensor:
        c, a_dim = self.cem, self.adapter.action_dim
        mu = torch.zeros(c.horizon, a_dim, device=self.device) if mu_init is None else mu_init.to(self.device).clone()
        sigma = torch.full((c.horizon, a_dim), float(c.var_scale), device=self.device)
        for _ in range(c.opt_steps):
            noise = torch.randn(c.num_samples, c.horizon, a_dim, generator=generator, device=self.device)
            actions = (mu + sigma * noise).clamp(-1.0, 1.0)
            actions[0] = mu.clamp(-1.0, 1.0)  # as thread0: the first sample is the mean itself
            cost = self.adapter.cost(ctx, goal, actions)
            top = torch.argsort(cost)[: c.topk]
            elite = actions[top]
            mu = elite.mean(dim=0)
            sigma = elite.std(dim=0)
        return mu


# ---------------------------------------------------------------------------------------------- adapters


class LeHamiAdapter:
    """``LeHamiWorldModel`` (frozen encoder inside) behind the planner interface.

    State of the observation history = the tokens of the last ``model.history`` frames (``Z_K`` from their difference,
    so the first plan of an episode, with the first frame twice, starts from ``Z_K = 0`` of a static scene). The goal is
    the tokens of one image (``Z_K`` of a single frame: no motion). Cost: ``MSE(Z_V) + lambda_k * MSE(Z_K)`` at the last
    step of the plan, each averaged over tokens and channels."""

    name = "lehami"

    def __init__(self, model, device: torch.device, lambda_k: float = 0.0):
        if getattr(model, "proprio_dim", 0):
            raise ValueError("the DMControl experiments are vision-only: build the model without proprio")
        model.eval()
        self.model = model
        self.device = device
        self.lambda_k = float(lambda_k)
        self.action_dim = int(model.action_dim)
        self.rollout_seconds = 0.0
        self.last_shapes: Dict[str, Any] = {}

    def _frames(self, frames_uint8: np.ndarray) -> torch.Tensor:
        return normalize_frames(frames_uint8).to(self.device).unsqueeze(0)  # (1, n, 3, H, W)

    @torch.no_grad()
    def goal(self, frame_uint8: np.ndarray):
        feats = self.model.encode_features(self._frames(frame_uint8[None]))
        z_k, z_v = self.model.token_extractor(feats)  # one frame: Z_K without motion
        return {"z_k": z_k, "z_v": z_v}

    @torch.no_grad()
    def context(self, frames_uint8: np.ndarray, prev_actions: Optional[np.ndarray] = None):
        feats = self.model.encode_features(self._frames(frames_uint8))
        z_k, z_v = self.model.token_extractor(feats[:, -self.model.history:])
        return {"z_k": z_k, "z_v": z_v}

    @torch.no_grad()
    def cost(self, ctx, goal, actions: torch.Tensor) -> torch.Tensor:
        s = actions.shape[0]
        sync(self.device)
        t0 = time.perf_counter()
        z_k_seq, z_v_seq = self.model.rollout(ctx["z_k"].expand(s, -1, -1), ctx["z_v"].expand(s, -1, -1), actions.float())
        sync(self.device)
        self.rollout_seconds += time.perf_counter() - t0
        self.last_shapes = {"z_v": tuple(z_v_seq.shape), "z_k": tuple(z_k_seq.shape)}
        cost = (z_v_seq[:, -1] - goal["z_v"]).pow(2).mean(dim=(1, 2))
        if self.lambda_k != 0.0:
            cost = cost + self.lambda_k * (z_k_seq[:, -1] - goal["z_k"]).pow(2).mean(dim=(1, 2))
        return cost

    def token_counts(self) -> Dict[str, Any]:
        m = self.model
        cfg = m.config
        injected = cfg.get("action_injection", "tokens") == "tokens"
        return {"n_v": int(cfg["num_v_tokens"]), "n_k": int(cfg["num_k_tokens"]),
                "n_v_plus_n_k": int(cfg["num_v_tokens"]) + int(cfg["num_k_tokens"]),
                "action_tokens_in_force_context": int(cfg.get("num_action_tokens", 1)) if injected else 0,
                "action_injection": cfg.get("action_injection", "tokens"), "proprio_tokens": 0,
                "note": "N_V + N_K state tokens per rollout step (rollout: batch x tokens x dim, no patch tokens)"}


class DinoWmAdapter:
    """thread0's ``VWorldModel`` (vision-only checkpoint) behind the planner interface.

    ``context`` encodes the observation history once (thread0's planner repeats the start frames per sample and encodes them
    ``num_samples`` times); the rollout is ``VWorldModel.rollout`` without that encoding: the visual part of the start latent
    is shared, the action slots are filled per sample (checked against ``wm.rollout`` by the selftest). Cost: MSE of the
    visual latent at the last step against the encoded goal image (no proprio term: it is a zero column)."""

    name = "dinowm"

    def __init__(self, wm, device: torch.device, action_mean: torch.Tensor, action_std: torch.Tensor, transform=None):
        wm.eval()  # thread0's VWorldModel.eval() returns None
        self.wm = wm
        self.device = device
        self.action_dim = int(action_mean.numel())
        self.mean = action_mean.to(device).float()
        self.std = action_std.to(device).float()
        self.transform = transform
        self.rollout_seconds = 0.0
        self.predictor_shapes: List[Any] = []

    def _obs(self, frames_uint8: np.ndarray) -> Dict[str, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(frames_uint8)).permute(0, 3, 1, 2).float() / 255.0
        x = self.transform(x) if self.transform is not None else (x - 0.5) / 0.5
        x = x.to(self.device).unsqueeze(0)
        return {"visual": x, "proprio": torch.zeros(1, x.shape[1], 1, device=self.device)}

    def norm(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions.float() - self.mean) / self.std

    @torch.no_grad()
    def goal(self, frame_uint8: np.ndarray):
        return self.wm.encode_obs(self._obs(frame_uint8[None]))["visual"]  # (1, 1, P, D)

    @torch.no_grad()
    def context(self, frames_uint8: np.ndarray, prev_actions: Optional[np.ndarray] = None):
        obs = self._obs(frames_uint8)
        n = obs["visual"].shape[1]
        prev = torch.zeros(n - 1, self.action_dim) if prev_actions is None else torch.as_tensor(prev_actions).float()
        prev = self.norm(prev.to(self.device)) if n > 1 else prev.to(self.device)
        # latent of the history frames with placeholder actions (the first n - 1 action slots are the real previous actions)
        dummy = torch.zeros(1, n, self.action_dim, device=self.device)
        if n > 1:
            dummy[0, : n - 1] = prev
        z = self.wm.encode(obs, dummy)
        return {"z": z, "n": n, "prev": prev}

    @torch.no_grad()
    def rollout(self, ctx, actions_norm: torch.Tensor) -> torch.Tensor:
        """Final-step visual latent ``(S, 1, P, D)`` of the plans ``actions_norm (S, H, A)`` (normalised)."""
        wm, n = self.wm, ctx["n"]
        s = actions_norm.shape[0]
        prev = ctx["prev"].unsqueeze(0).expand(s, -1, -1) if n > 1 else actions_norm[:, :0]
        act = torch.cat([prev, actions_norm], dim=1)  # (S, n - 1 + H, A): act[:, :n] belong to the n history frames
        z = ctx["z"].expand(s, -1, -1, -1).clone()
        z = wm.replace_actions_from_z(z, act[:, :n])
        rest = act[:, n:]
        for t in range(rest.shape[1]):
            window = z[:, -wm.num_hist:]
            if len(self.predictor_shapes) < 64:
                self.predictor_shapes.append(tuple(window.shape))
            z_pred = wm.predict(window)
            z_new = wm.replace_actions_from_z(z_pred[:, -1:], rest[:, t:t + 1])
            z = torch.cat([z, z_new], dim=1)
        z_pred = wm.predict(z[:, -wm.num_hist:])
        z = torch.cat([z, z_pred[:, -1:]], dim=1)
        z_obs, _ = wm.separate_emb(z)
        return z_obs["visual"][:, -1:]

    @torch.no_grad()
    def cost(self, ctx, goal, actions: torch.Tensor) -> torch.Tensor:
        sync(self.device)
        t0 = time.perf_counter()
        last = self.rollout(ctx, self.norm(actions))
        sync(self.device)
        self.rollout_seconds += time.perf_counter() - t0
        return (last - goal).pow(2).mean(dim=(1, 2, 3))

    def token_counts(self) -> Dict[str, Any]:
        shapes = self.predictor_shapes
        patches = None
        if shapes:
            patches = shapes[0][2]
        return {"patches_per_frame": patches, "num_hist": int(self.wm.num_hist),
                "tokens_per_predictor_call_full_context": None if patches is None else patches * int(self.wm.num_hist),
                "max_frames_seen_in_a_predictor_call": max((s[1] for s in shapes), default=None),
                "note": "patch tokens per frame x context frames; the action embedding is concatenated to every patch token "
                        "(concat_dim 1), not an extra token"}


# ---------------------------------------------------------------------------------------------- metrics


def episode_metrics(rewards_env: Sequence[float], reward_min: float, last_env_steps: int = 200) -> Dict[str, Any]:
    """Spec 5.3 for one episode. ``rewards_env`` has one entry per env step. ``hold`` uses the last
    ``min(last_env_steps, n)`` env steps."""
    r = np.asarray(rewards_env, dtype=np.float64)
    tail = r[-min(int(last_env_steps), r.size):]
    return {"return": float(r.sum()), "reach": float(bool((r >= reward_min).any())),
            "hold": float((tail >= reward_min).mean()), "env_steps": int(r.size),
            "hold_window_env_steps": int(tail.size)}


def aggregate(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for key in ("return", "reach", "hold"):
        out[key] = float(np.mean([e[key] for e in episodes])) if episodes else None
    return out


# ---------------------------------------------------------------------------------------------- episodes


def generator_for(device: torch.device, plan_seed: int, init_seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(plan_seed) * 1_000_003 + int(init_seed))
    return g


def _recording() -> bool:
    from . import action_record

    return action_record.enabled()


def run_episode(env, adapter, goal, cem: CemConfig, init_seed: int, plan_seed: int, device: torch.device,
                obs_history: int = 2, record_steps: Optional[int] = None, last_env_steps: int = 200,
                on_plan: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Plays one whole episode with the planner. Planning time (``plan_seconds``: encoding the history, the CEM, cost
    computation; no simulator, no rendering) is recorded per replanning together with the model-rollout part."""
    T = int(record_steps or env.record_steps)
    n_hist = int(obs_history)
    planner = CemPlanner(adapter, cem, device)
    gen = generator_for(device, plan_seed, init_seed)
    env.reset(seed=init_seed)
    frame = env.render()
    frames: Deque[np.ndarray] = deque([frame] * n_hist, maxlen=n_hist)
    prev: Deque[np.ndarray] = deque([np.zeros(env.action_dim, np.float32)] * max(n_hist - 1, 0), maxlen=max(n_hist - 1, 1))
    rewards: List[float] = []
    executed_all: List[np.ndarray] = []  # kept only for lehami.action_record (off by default); not read otherwise
    plans: List[Dict[str, Any]] = []
    mu_next: Optional[torch.Tensor] = None
    t = 0
    k = cem.n_taken_actions
    while t < T:
        sync(device)
        t0 = time.perf_counter()
        adapter.rollout_seconds = 0.0
        ctx = adapter.context(np.stack(list(frames)), np.stack(list(prev)) if n_hist > 1 else None)
        actions = planner.plan(ctx, goal, gen, mu_next if cem.warm_start else None)
        sync(device)
        total = time.perf_counter() - t0
        plans.append({"t": t, "plan_seconds": total, "wm_rollout_seconds": adapter.rollout_seconds})
        if on_plan:
            on_plan(plans[-1])
        take = min(k, T - t)
        executed = actions[:take].detach().cpu().numpy()
        executed_all.append(executed)
        for j in range(take):
            _, _, _, env_r, done = env.step(executed[j])
            rewards.extend(env_r)
            t += 1
            prev.append(executed[j].astype(np.float32))
            if t < T and j >= take - n_hist:  # only the frames the next replanning will look at
                frames.append(env.render())
        if cem.warm_start and cem.horizon > k:
            mu_next = torch.cat([actions[k:], torch.zeros(k, env.action_dim, device=actions.device)], dim=0)
        else:
            mu_next = None
    metrics = episode_metrics(rewards, env.reward_min, last_env_steps)
    if _recording():
        from . import action_record

        action_record.put_dmc(init_seed, np.concatenate(executed_all, axis=0))
    secs = [p["plan_seconds"] for p in plans]
    metrics.update(init_seed=int(init_seed), n_plans=len(plans), plan_seconds_total=float(sum(secs)),
                   wm_rollout_seconds_total=float(sum(p["wm_rollout_seconds"] for p in plans)),
                   plan_ms_per_executed_action=1000.0 * sum(secs) / T, executed_actions=T)
    return metrics


def run_random_episode(env, init_seed: int, plan_seed: int, record_steps: Optional[int] = None,
                       last_env_steps: int = 200) -> Dict[str, Any]:
    """The ``random`` control: uniform random actions from the same initial state, no planner (no rendering)."""
    T = int(record_steps or env.record_steps)
    rng = np.random.RandomState(int(plan_seed) * 1_000_003 + int(init_seed))
    env.reset(seed=init_seed)
    rewards: List[float] = []
    for _ in range(T):
        _, _, _, env_r, _ = env.step(rng.uniform(-1.0, 1.0, size=env.action_dim))
        rewards.extend(env_r)
    out = episode_metrics(rewards, env.reward_min, last_env_steps)
    out["init_seed"] = int(init_seed)
    return out


def init_seed_list(spec: Dict[str, Any]) -> List[int]:
    return [int(spec["base"]) + i for i in range(int(spec["n"]))]


def run_episodes(env, adapter, goal, cem: CemConfig, init_seeds: Sequence[int], plan_seed: int, device: torch.device,
                 obs_history: int, record_steps: int, last_env_steps: int, log=print) -> Dict[str, Any]:
    eps = []
    for i, s in enumerate(init_seeds):
        eps.append(run_episode(env, adapter, goal, cem, s, plan_seed, device, obs_history, record_steps, last_env_steps))
        log(f"  episode {i + 1}/{len(init_seeds)} (init seed {s}): return {eps[-1]['return']:.1f}, "
            f"{eps[-1]['plan_ms_per_executed_action']:.1f} ms planning per executed action")
    agg = aggregate(eps)
    agg.update(
        episodes=eps, init_seeds=[int(s) for s in init_seeds],
        returns=[e["return"] for e in eps], reach_list=[e["reach"] for e in eps], hold_list=[e["hold"] for e in eps],
        plan_ms_per_executed_action_mean=float(np.mean([e["plan_ms_per_executed_action"] for e in eps])),
        wm_rollout_share=float(sum(e["wm_rollout_seconds_total"] for e in eps) / max(sum(e["plan_seconds_total"] for e in eps), 1e-12)))
    return agg


# ---------------------------------------------------------------------------------------------- efficiency / wallclock


def measure_efficiency(env, adapter, goal, cem: CemConfig, device: torch.device, init_seed: int, plans: int, discard_first: int,
                       obs_history: int = 2, seed: int = 0) -> Dict[str, Any]:
    """Spec 4.4: one episode (the first observation of ``init_seed``), ``plans`` CEM calls on it, the first ``discard_first``
    dropped, median of the rest. Per call: ``total`` = encoding the history + CEM (all rollouts, costs); no simulator.
    ``ms_per_action`` = call time / executed actions per plan. Peak CUDA memory over the calls."""
    env.reset(seed=init_seed)
    frames = np.stack([env.render()] * obs_history)
    prev = np.zeros((max(obs_history - 1, 0), env.action_dim), np.float32) if obs_history > 1 else None
    planner = CemPlanner(adapter, cem, device)
    totals, rolls = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if hasattr(adapter, "predictor_shapes"):
        adapter.predictor_shapes.clear()
    for i in range(plans):
        gen = generator_for(device, seed + i, init_seed)
        adapter.rollout_seconds = 0.0
        sync(device)
        t0 = time.perf_counter()
        ctx = adapter.context(frames, prev)
        planner.plan(ctx, goal, gen, None)
        sync(device)
        totals.append(time.perf_counter() - t0)
        rolls.append(adapter.rollout_seconds)
    keep = slice(int(discard_first), None)
    if not totals[keep]:
        raise ValueError("plans must be larger than discard_first")
    k = cem.n_taken_actions
    per_action = lambda xs: [1000.0 * x / k for x in xs]  # noqa: E731
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    return {"init_seed": int(init_seed), "plans": plans, "discarded_first": int(discard_first),
            "executed_actions_per_plan": k, "total_ms_per_action_median": statistics.median(per_action(totals[keep])),
            "wm_rollout_ms_per_action_median": statistics.median(per_action(rolls[keep])),
            "total_ms_per_action_all": per_action(totals), "wm_rollout_ms_per_action_all": per_action(rolls),
            "peak_gpu_memory_allocated_bytes": peak, "tokens": adapter.token_counts(),
            "scope": "history encoding + CEM (all model rollouts and costs); no simulator, no rendering; batch of 1 episode",
            "cem": dict(cem.__dict__)}


def choose_wallclock_samples(make_adapter: Callable[[], Any], env, goal, cem: CemConfig, device: torch.device,
                             grid: Sequence[int], reference_ms: float, timing_init_seeds: Sequence[int], plans: int,
                             discard_first: int, obs_history: int = 2) -> Dict[str, Any]:
    """The ``wallclock`` arm (spec 4.3 / 5.2): the largest ``num_samples`` of ``grid`` whose measured planning time
    (``total_ms_per_action_median``, mean over the timing episodes) does not exceed ``reference_ms`` (DINO-WM's ``default``
    arm). The success rate is not looked at. None fits: the smallest of the grid is used and ``none_fit`` is true."""
    rows = []
    for s in grid:
        c = CemConfig(**dict(cem.__dict__, num_samples=int(s), topk=min(cem.topk, int(s))))
        per_ep = [measure_efficiency(env, make_adapter(), goal, c, device, seed_, plans, discard_first, obs_history)
                  for seed_ in timing_init_seeds]
        rows.append({"num_samples": int(s), "ms_per_action": float(np.mean([p["total_ms_per_action_median"] for p in per_ep])),
                     "per_episode": [p["total_ms_per_action_median"] for p in per_ep]})
    fits = [r for r in rows if r["ms_per_action"] <= reference_ms]
    chosen = max(fits, key=lambda r: r["num_samples"]) if fits else min(rows, key=lambda r: r["num_samples"])
    return {"reference_ms_per_action": reference_ms, "grid": rows, "chosen_num_samples": chosen["num_samples"],
            "none_fit": not fits, "timing_init_seeds": [int(s) for s in timing_init_seeds]}
