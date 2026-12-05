"""State-input SAC in torch (experiments 040 / 041, spec 5.1). No dependency besides torch / numpy / dm_control.

Standard SAC: tanh-Gaussian actor, two Q networks with target copies, learned temperature. Rewards of the
``action_repeat`` env steps are summed. Hyper-parameters are the defaults of ``SacConfig`` (not tuned; the config
file of the experiment may override any of them under ``agent.sac``).

``train_agent`` trains for ``total_env_steps`` env steps, and every ``snapshot_every_env_steps`` it evaluates the policy
without noise on ``eval_episodes_per_snapshot`` episodes (reset seeds ``eval_seed_base + i``) and saves
``snapshot_<env_steps>.pt`` (actor only) plus a line in ``snapshots.json``. ``last.pt`` (everything including the replay
buffer) is written at the same time, so the same command resumes after a crash. A resumed run is not bit-identical to an
uninterrupted one (the replay sampling stream restarts); the environment resets are seeded by the episode counter.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dmc_env import DmcEnv

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


@dataclass
class SacConfig:
    hidden_dim: int = 256
    hidden_layers: int = 2
    batch_size: int = 256
    lr: float = 1e-3
    discount: float = 0.99
    tau: float = 0.01
    init_temperature: float = 0.1
    seed_steps: int = 1000          # agent steps (action-repeat units) of uniformly random actions first
    updates_per_step: int = 1
    target_update_every: int = 1
    buffer_size: int = 1_000_000
    threads: int = 2                # torch threads (small networks: more threads do not help)
    train_seed_base: int = 100_000  # env.reset seeds of the training episodes: base + episode counter


def mlp(in_dim: int, hidden: int, layers: int, out_dim: int) -> nn.Sequential:
    dims = [in_dim] + [hidden] * layers
    modules: List[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        modules += [nn.Linear(a, b), nn.ReLU()]
    modules.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*modules)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.net = mlp(obs_dim, hidden, layers, 2 * action_dim)
        self.dims = {"obs_dim": obs_dim, "action_dim": action_dim, "hidden": hidden, "layers": layers}

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (torch.tanh(log_std) + 1.0)
        std = log_std.exp()
        noise = torch.randn_like(mu)
        pre = mu if deterministic else mu + noise * std
        action = torch.tanh(pre)
        log_prob = (-0.5 * noise.pow(2) - log_std).sum(-1, keepdim=True) - 0.5 * np.log(2 * np.pi) * mu.shape[-1]
        log_prob = log_prob - torch.log(1 - action.pow(2) + 1e-6).sum(-1, keepdim=True)
        return action, log_prob

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self(x, deterministic)[0][0].numpy()


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.q1 = mlp(obs_dim + action_dim, hidden, layers, 1)
        self.q2 = mlp(obs_dim + action_dim, hidden, layers, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.action = np.zeros((self.capacity, action_dim), np.float32)
        self.reward = np.zeros((self.capacity, 1), np.float32)
        self.size = 0
        self.pos = 0

    def add(self, obs, action, reward, next_obs) -> None:
        i = self.pos
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i] = obs, action, reward, next_obs
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.RandomState):
        idx = rng.randint(0, self.size, size=n)
        t = lambda a: torch.as_tensor(a[idx])  # noqa: E731
        return t(self.obs), t(self.action), t(self.reward), t(self.next_obs)

    def state(self) -> Dict[str, Any]:
        n = self.size
        return {"obs": self.obs[:n].copy(), "next_obs": self.next_obs[:n].copy(), "action": self.action[:n].copy(),
                "reward": self.reward[:n].copy(), "size": self.size, "pos": self.pos}

    def load(self, state: Dict[str, Any]) -> None:
        n = int(state["size"])
        self.obs[:n], self.next_obs[:n], self.action[:n], self.reward[:n] = (
            state["obs"], state["next_obs"], state["action"], state["reward"])
        self.size, self.pos = n, int(state["pos"])


class SacAgent:
    def __init__(self, obs_dim: int, action_dim: int, cfg: SacConfig):
        self.cfg = cfg
        self.actor = Actor(obs_dim, action_dim, cfg.hidden_dim, cfg.hidden_layers)
        self.critic = Critic(obs_dim, action_dim, cfg.hidden_dim, cfg.hidden_layers)
        self.target = Critic(obs_dim, action_dim, cfg.hidden_dim, cfg.hidden_layers)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_alpha = nn.Parameter(torch.tensor(float(np.log(cfg.init_temperature))))
        self.target_entropy = -float(action_dim)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.updates = 0

    def update(self, batch) -> Dict[str, float]:
        obs, action, reward, next_obs = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_action, next_logp = self.actor(next_obs)
            t1, t2 = self.target(next_obs, next_action)
            target_q = reward + self.cfg.discount * (torch.min(t1, t2) - alpha * next_logp)
        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        new_action, logp = self.actor(obs)
        q1n, q2n = self.critic(obs, new_action)
        actor_loss = (alpha * logp - torch.min(q1n, q2n)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = (self.log_alpha.exp() * (-logp.detach() - self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        self.updates += 1
        if self.updates % self.cfg.target_update_every == 0:
            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                    tp.lerp_(p, self.cfg.tau)
        return {"critic_loss": float(critic_loss.detach()), "actor_loss": float(actor_loss.detach()), "alpha": float(alpha)}

    def state_dict(self) -> Dict[str, Any]:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "target": self.target.state_dict(),
                "log_alpha": self.log_alpha.detach().clone(), "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(), "alpha_opt": self.alpha_opt.state_dict(),
                "updates": self.updates}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        self.updates = int(state["updates"])


# ---------------------------------------------------------------------------------------------- policies


def load_actor(path) -> Actor:
    """The actor saved in a ``snapshot_<n>.pt``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(**{"obs_dim": payload["dims"]["obs_dim"], "action_dim": payload["dims"]["action_dim"],
                     "hidden": payload["dims"]["hidden"], "layers": payload["dims"]["layers"]})
    actor.load_state_dict(payload["actor"])
    actor.eval()
    return actor


def run_episode(env: DmcEnv, policy, seed: int, noise_std: float = 0.0, rng: Optional[np.random.RandomState] = None,
                record: bool = False) -> Dict[str, Any]:
    """One episode. ``policy(obs) -> action in [-1, 1]`` or the string ``"uniform_random"``. Gaussian ``noise_std`` is
    added to the action, which is then clipped to ``[-1, 1]``. Returns the return (sum of env-step rewards) and, with
    ``record``, the per-record-step actions."""
    obs = env.reset(seed=seed)
    done = False
    total = 0.0
    actions: List[np.ndarray] = []
    while not done:
        if isinstance(policy, str):
            if policy != "uniform_random":
                raise ValueError(policy)
            action = rng.uniform(-1.0, 1.0, size=env.action_dim)
        else:
            action = policy(obs)
            if noise_std > 0:
                action = action + noise_std * rng.randn(env.action_dim)
        action = np.clip(action, -1.0, 1.0)
        obs, reward, _, _, done = env.step(action)
        total += reward
        if record:
            actions.append(action)
    return {"return": total, "actions": np.asarray(actions) if record else None}


def evaluate(actor: Actor, env: DmcEnv, n_episodes: int, seed_base: int) -> Dict[str, Any]:
    returns = [run_episode(env, lambda o: actor.act(o, True), seed_base + i)["return"] for i in range(n_episodes)]
    return {"mean": float(np.mean(returns)), "std": float(np.std(returns)), "returns": returns}


# ---------------------------------------------------------------------------------------------- training


def train_agent(env_kwargs: Dict[str, Any], out_dir: Path, seed: int, total_env_steps: int, snapshot_every_env_steps: int,
                eval_episodes_per_snapshot: int, eval_seed_base: int, sac: Optional[Dict[str, Any]] = None,
                log=print, snapshot_window_env_steps: Optional[Sequence[int]] = None,
                legacy_rng_every_env_steps: Optional[int] = None) -> Dict[str, Any]:
    """Trains SAC and writes ``out_dir/snapshot_<env_steps>.pt``, ``snapshots.json``, ``last.pt``, ``train_log.jsonl``.
    Returns a summary with the wall-clock and the throughput.

    A snapshot (and its evaluation: ``eval_episodes_per_snapshot`` noise-free episodes on the fixed seeds
    ``eval_seed_base``...) is made at every multiple of ``snapshot_every_env_steps`` and at the last step. With
    ``snapshot_window_env_steps = [lo, hi]`` only the snapshots with ``lo <= env steps <= hi`` are made. Evaluation uses
    its own environment and the numpy generator of the training stays untouched, but ``Actor.forward`` draws noise from
    torch's global generator even for the deterministic action, so an evaluation advances it.
    ``legacy_rng_every_env_steps``: evaluations at other env steps than the multiples of this value restore the torch
    generator afterwards. A run with a finer interval then draws the same random numbers as the run with this interval
    (the extra snapshots do not change the training), up to CPU floating-point determinism. With a window the evaluations
    outside it are not run, so the generator is no longer advanced at the old run's 10k marks outside the window: the run
    then does NOT reproduce the old one (use the window only when that is acceptable; the 041 remedy leaves it null)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SacConfig(**(sac or {}))
    torch.set_num_threads(cfg.threads)
    env = DmcEnv(seed=seed, **env_kwargs)
    eval_env = DmcEnv(seed=seed, **env_kwargs)
    repeat = env.action_repeat
    total_agent_steps = total_env_steps // repeat
    snap_every = max(1, snapshot_every_env_steps // repeat)
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    agent = SacAgent(env.obs_dim, env.action_dim, cfg)
    buffer = ReplayBuffer(env.obs_dim, env.action_dim, min(cfg.buffer_size, total_agent_steps + 1))
    snapshots: List[Dict[str, Any]] = []
    step, episode = 0, 0
    last = out_dir / "last.pt"
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        agent.load_state_dict(state["agent"])
        buffer.load(state["buffer"])
        step, episode, snapshots = int(state["step"]), int(state["episode"]), list(state["snapshots"])
        if "rng_numpy" in state:  # exact resume (runs from before this key was saved reseed instead)
            rng = np.random.RandomState()
            rng.set_state(state["rng_numpy"])
            torch.set_rng_state(state["rng_torch"])
        else:
            rng = np.random.RandomState(seed + 1000 * (len(snapshots) + 1))
            torch.manual_seed(seed + 1000 * (len(snapshots) + 1))
        log(f"resumed from {last}: {step * repeat} env steps, {len(snapshots)} snapshots")
    train_log = out_dir / "train_log.jsonl"
    t_start = time.time()
    t_update = 0.0
    t_env = 0.0
    done_steps_this_run = 0
    obs = env.reset(seed=cfg.train_seed_base + episode)
    ep_return = 0.0
    while step < total_agent_steps:
        t0 = time.perf_counter()
        if step < cfg.seed_steps:
            action = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
        else:
            action = agent.actor.act(obs, deterministic=False)
        next_obs, reward, _, _, done = env.step(action)
        t_env += time.perf_counter() - t0
        buffer.add(obs, action, reward, next_obs)  # a time limit is not a terminal state: no done flag
        ep_return += reward
        obs = next_obs
        step += 1
        done_steps_this_run += 1
        if done:
            episode += 1
            with train_log.open("a") as handle:
                handle.write(json.dumps({"env_steps": step * repeat, "episode": episode, "return": ep_return}) + "\n")
            obs = env.reset(seed=cfg.train_seed_base + episode)
            ep_return = 0.0
        if step >= cfg.seed_steps and buffer.size >= cfg.batch_size:
            t0 = time.perf_counter()
            for _ in range(cfg.updates_per_step):
                agent.update(buffer.sample(cfg.batch_size, rng))
            t_update += time.perf_counter() - t0
        if step % snap_every == 0 or step == total_agent_steps:
            env_steps = step * repeat
            if snapshot_window_env_steps is not None and not (
                    int(snapshot_window_env_steps[0]) <= env_steps <= int(snapshot_window_env_steps[1])):
                continue
            if any(s["env_steps"] == env_steps for s in snapshots):
                continue
            torch_state = torch.get_rng_state()
            result = evaluate(agent.actor, eval_env, eval_episodes_per_snapshot, eval_seed_base)
            if legacy_rng_every_env_steps and env_steps % int(legacy_rng_every_env_steps) != 0:
                torch.set_rng_state(torch_state)
            name = f"snapshot_{env_steps:07d}.pt"
            torch.save({"actor": agent.actor.state_dict(), "dims": agent.actor.dims, "env_steps": env_steps},
                       out_dir / name)
            snapshots.append({"env_steps": env_steps, "file": name, "eval_return": result["mean"],
                              "eval_return_std": result["std"], "eval_returns": result["returns"]})
            (out_dir / "snapshots.json").write_text(json.dumps(
                {"config": asdict(cfg), "eval_seed_base": eval_seed_base, "snapshots": snapshots}, indent=2))
            torch.save({"agent": agent.state_dict(), "buffer": buffer.state(), "step": step, "episode": episode,
                        "snapshots": snapshots, "rng_numpy": rng.get_state(), "rng_torch": torch.get_rng_state()}, last)
            log(f"env_steps {env_steps}: eval return {result['mean']:.1f} (+- {result['std']:.1f}), "
                f"{time.time() - t_start:.0f} s")
    wall = time.time() - t_start
    return {"snapshots": snapshots, "agent_steps": step, "env_steps": step * repeat, "wall_seconds_this_run": wall,
            "agent_steps_this_run": done_steps_this_run, "env_step_seconds": t_env, "update_seconds": t_update,
            "agent_steps_per_second": done_steps_this_run / max(wall, 1e-9), "sac": asdict(cfg),
            "torch_threads": cfg.threads}
