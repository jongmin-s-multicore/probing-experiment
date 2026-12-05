"""DeepMind Control environment wrapper for experiments 029-041 (spec section 5.1).

* ``DmcEnv``: ``dm_control.suite`` with action repeat, an episode counted in env steps, per-env-step rewards,
  224 x 224 rendering and physics-state access (qpos / qvel).
* goal states: ``goal_state(domain)`` (Cartpole: cart at the centre, pole upright, zero velocity; Ball-in-cup: the ball
  at rest in the cup) and ``render_goal`` (rendered from a directly set physics state).
* ``ensure_backend`` / ``probe_backend``: MuJoCo needs an OpenGL backend for ``render`` only. ``MUJOCO_GL`` must be
  set before ``dm_control`` is imported, so this module sets it (default ``egl``) at the top of ``DmcEnv`` creation.

Only ``dm_control`` and ``mujoco`` (and numpy) are needed; torch is not imported here.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BACKENDS = ("egl", "osmesa", "glfw")
DEFAULT_BACKEND = "egl"
# what the reward means at the goal; used by the metrics and the acceptance check
GOAL_REWARD_MIN = {"cartpole": 0.8, "ball_in_cup": 1.0}


def ensure_backend(name: Optional[str] = None) -> str:
    """Sets ``MUJOCO_GL`` (and ``PYOPENGL_PLATFORM`` for egl / osmesa) when it is not set yet; returns the backend.

    An already set ``MUJOCO_GL`` is kept (an explicit environment wins over the config). Must run before the first
    ``import dm_control``; raises if dm_control is already imported with another backend."""
    current = os.environ.get("MUJOCO_GL")
    wanted = current or name or DEFAULT_BACKEND
    if wanted not in BACKENDS:
        raise ValueError(f"MUJOCO_GL must be one of {BACKENDS}, got {wanted!r}")
    if current is None:
        os.environ["MUJOCO_GL"] = wanted
        if wanted in ("egl", "osmesa"):
            os.environ.setdefault("PYOPENGL_PLATFORM", wanted)
    return wanted


def probe_backend(name: str, timeout: float = 120.0) -> Dict[str, Any]:
    """Renders one frame in a fresh process with ``MUJOCO_GL=name`` (a failed GL initialisation can abort the
    process, so it is not tried in this one). Returns ``{"backend", "ok", "seconds", "error"}``."""
    code = (
        "import time,numpy as np;t=time.time();"
        "from dm_control import suite;e=suite.load('cartpole','swingup');e.reset();"
        "img=e.physics.render(64,64,camera_id=0);"
        "assert img.shape==(64,64,3) and img.std()>0;print('OK',time.time()-t)"
    )
    env = dict(os.environ, MUJOCO_GL=name)
    env.pop("PYOPENGL_PLATFORM", None)
    if name in ("egl", "osmesa"):
        env["PYOPENGL_PLATFORM"] = name
    start = time.time()
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"backend": name, "ok": False, "seconds": time.time() - start, "error": "timeout"}
    ok = done.returncode == 0 and "OK" in done.stdout
    return {"backend": name, "ok": ok, "seconds": time.time() - start,
            "error": None if ok else (done.stderr.strip().splitlines() or ["failed"])[-1][:300]}


class DmcEnv:
    """One dm_control task with action repeat.

    ``step(action)`` applies the same action for ``action_repeat`` env steps and returns
    ``(obs, reward_sum, reward_last, rewards, done)`` where ``rewards`` has one entry per env step taken.
    An episode ends after ``episode_env_steps`` env steps (default 1000: the native limit of both tasks).
    ``reset(seed)`` reseeds the task's random generator, so an initial state is a function of the seed only."""

    def __init__(self, domain: str, task: str, action_repeat: int = 4, episode_env_steps: int = 1000,
                 image_size: int = 224, camera_id: int = 0, seed: int = 0, backend: Optional[str] = None):
        ensure_backend(backend)
        from dm_control import suite

        self.domain, self.task = domain, task
        self.action_repeat = int(action_repeat)
        self.episode_env_steps = int(episode_env_steps)
        self.image_size = int(image_size)
        self.camera_id = int(camera_id)
        self.env = suite.load(domain, task, task_kwargs={"random": int(seed)})
        native = int(round(self.env._step_limit)) if hasattr(self.env, "_step_limit") else self.episode_env_steps
        if self.episode_env_steps > native:
            raise ValueError(f"episode_env_steps {self.episode_env_steps} exceeds the native limit {native} of {domain}/{task}")
        if self.episode_env_steps % self.action_repeat:
            raise ValueError("episode_env_steps must be a multiple of action_repeat")
        spec = self.env.action_spec()
        self.action_dim = int(spec.shape[0])
        self.action_low = np.asarray(spec.minimum, dtype=np.float64)
        self.action_high = np.asarray(spec.maximum, dtype=np.float64)
        self.record_steps = self.episode_env_steps // self.action_repeat
        self.physics = self.env.physics
        self.nq, self.nv = int(self.physics.model.nq), int(self.physics.model.nv)
        self._env_steps = 0
        self.obs_dim = int(sum(int(np.prod(v.shape)) for v in self.env.observation_spec().values()))
        self.reward_min = GOAL_REWARD_MIN[domain]

    # ------------------------------------------------------------------ state
    @staticmethod
    def flatten(obs) -> np.ndarray:
        return np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in obs.values()])

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.env.task.random.seed(int(seed))
        ts = self.env.reset()
        self._env_steps = 0
        return self.flatten(ts.observation)

    def step(self, action) -> Tuple[np.ndarray, float, float, List[float], bool]:
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), self.action_low, self.action_high)
        rewards: List[float] = []
        ts = None
        for _ in range(self.action_repeat):
            ts = self.env.step(action)
            rewards.append(float(ts.reward or 0.0))
            self._env_steps += 1
            if ts.last() or self._env_steps >= self.episode_env_steps:
                break
        done = bool(ts.last() or self._env_steps >= self.episode_env_steps)
        return self.flatten(ts.observation), float(sum(rewards)), rewards[-1], rewards, done

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.physics.data.qpos.copy(), self.physics.data.qvel.copy()

    def set_state(self, qpos, qvel) -> None:
        """Sets the physics state directly (no simulation step)."""
        with self.physics.reset_context():
            self.physics.data.qpos[:] = np.asarray(qpos, dtype=np.float64)
            self.physics.data.qvel[:] = np.asarray(qvel, dtype=np.float64)

    def render(self) -> np.ndarray:
        return self.physics.render(self.image_size, self.image_size, camera_id=self.camera_id)

    def reward(self) -> float:
        """The reward function of the task at the current physics state (no step)."""
        return float(self.env.task.get_reward(self.physics))


# ---------------------------------------------------------------------------------------------- goal states


def goal_state(domain: str, env: DmcEnv) -> Dict[str, Any]:
    """The goal physics state of the task (spec 5.1).

    * ``cartpole``: ``qpos = (0, 0)`` (cart at the centre, pole angle 0 = upright), ``qvel = 0``.
    * ``ball_in_cup``: the ball at rest in the cup. The resting state is found by dropping the ball into the cup with
      zero action until everything stops (the cup sinks to the height where its actuator balances gravity), then that
      state is set directly with zero velocity. ``reward`` is the task reward at the set state."""
    nq, nv = env.nq, env.nv
    if domain == "cartpole":
        qpos, qvel, info = np.zeros(nq), np.zeros(nv), {"how": "set directly: cart 0, pole angle 0 (upright), velocity 0"}
    elif domain == "ball_in_cup":
        env.reset(seed=0)
        env.set_state(np.array([0.0, 0.0, 0.0, 0.36]), np.zeros(nv))  # ball above the cup bottom, centred
        zero = np.zeros(env.action_dim)
        settled = False
        for i in range(2000):
            env.env.step(zero)
            speed = float(np.abs(env.physics.data.qvel).max())
            if i > 50 and speed < 1e-6:
                settled = True
                break
        qpos = env.physics.data.qpos.copy()
        qvel = np.zeros(nv)
        info = {"how": "ball dropped into the cup with zero action until it stopped; the state is then set directly "
                       "with zero velocity", "settled": settled, "steps": i + 1}
    else:
        raise ValueError(f"no goal state for domain {domain!r}")
    env.set_state(qpos, qvel)
    info.update(qpos=[float(x) for x in qpos], qvel=[float(x) for x in qvel], reward=env.reward())
    return info


def render_goal(env: DmcEnv, info: Dict[str, Any]) -> np.ndarray:
    """The goal image: the state of ``info`` set directly, then rendered (uint8 ``(H, W, 3)``)."""
    env.set_state(info["qpos"], info["qvel"])
    return env.render()


# ---------------------------------------------------------------------------------------------- probe targets


def state_targets(domain: str, qpos: np.ndarray) -> np.ndarray:
    """Physical read-out targets from ``qpos (..., nq)`` (spec 4.5): Cartpole ``[cart_x, sin(pole), cos(pole)]``;
    Ball-in-cup ``[cup_x, cup_z, ball_x, ball_z]`` (the joint coordinates: slides)."""
    qpos = np.asarray(qpos, dtype=np.float64)
    if domain == "cartpole":
        return np.stack([qpos[..., 0], np.sin(qpos[..., 1]), np.cos(qpos[..., 1])], axis=-1).astype(np.float32)
    if domain == "ball_in_cup":
        return qpos[..., :4].astype(np.float32)
    raise ValueError(domain)


def target_names(domain: str) -> List[str]:
    return {"cartpole": ["cart_x", "pole_sin", "pole_cos"],
            "ball_in_cup": ["cup_x", "cup_z", "ball_x", "ball_z"]}[domain]


def state_errors(domain: str, pred: np.ndarray, qpos: np.ndarray) -> Dict[str, float]:
    """Mean physical errors of probe outputs ``pred (n, k)`` against the true ``qpos (n, nq)``.

    Cartpole: ``cart_x_abs`` (m) and ``pole_angle_abs_rad`` (wrapped to [0, pi]); Ball-in-cup: ``cup_xz_dist`` and
    ``ball_xz_dist`` (m)."""
    pred = np.asarray(pred, dtype=np.float64)
    qpos = np.asarray(qpos, dtype=np.float64)
    if domain == "cartpole":
        ang = np.arctan2(pred[:, 1], pred[:, 2]) - qpos[:, 1]
        ang = np.abs(np.arctan2(np.sin(ang), np.cos(ang)))
        return {"cart_x_abs": float(np.abs(pred[:, 0] - qpos[:, 0]).mean()), "pole_angle_abs_rad": float(ang.mean())}
    return {"cup_xz_dist": float(np.linalg.norm(pred[:, 0:2] - qpos[:, 0:2], axis=-1).mean()),
            "ball_xz_dist": float(np.linalg.norm(pred[:, 2:4] - qpos[:, 2:4], axis=-1).mean())}


def measure_render_speed(env: DmcEnv, n: int = 30) -> float:
    """Frames per second of ``env.render()`` (after one warm-up render)."""
    env.reset(seed=0)
    env.render()
    start = time.perf_counter()
    for _ in range(n):
        env.render()
    return n / (time.perf_counter() - start)
