"""Trajectory datasets for the LeHami world model.

Every item is a dict of tensors with the time axis first:

* ``obs``     ``(T_total, P, D_enc)`` spatial patch features
* ``actions`` ``(T_total - 1, A)``; ``actions[t]`` acts between frames ``t`` and ``t + 1``
* ``pos`` / ``vel`` ``(T_total, N, 2)`` ground truth (always for synthetic data, optional on disk)
* ``proprio`` ``(T_total, D_p)`` optional, one row per frame (used by models built with ``proprio_dim > 0``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")
SPLIT_SEED_OFFSETS = {"train": 0, "val": 100_003, "test": 200_003}
DEFAULT_SYNTHETIC_TRAJECTORIES = {"train": 2048, "val": 256, "test": 256}


def _as_float64(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


class SyntheticPhysicsDataset(Dataset):
    """Several unit-mass discs in the box ``[-1, 1]^2``.

    Dynamics: each disc is tied to its own anchor by a spring, consecutive discs are
    chained by springs, discs collide with each other and with the walls, and velocity is
    damped linearly. The 2-D action is a force on disc 0 and follows a smooth AR(1) process
    clipped to ``[-1, 1]``. Integration is semi-implicit Euler with ``sim_substeps`` per frame.

    Features: every patch of a ``grid_size x grid_size`` grid sums a fixed embedding per
    disc, weighted by a Gaussian of the distance between patch centre and disc, followed by
    ``tanh``. A single frame therefore carries positions only; velocities are visible only
    across frames.

    Trajectories depend on ``seed + SPLIT_SEED_OFFSETS[split]``. The feature map depends
    only on ``feature_seed`` so that all splits and seeds share one feature space.
    """

    action_dim = 2

    def __init__(
        self,
        split: str = "train",
        num_trajectories: int = 1024,
        seq_len: int = 8,
        seed: int = 0,
        num_entities: int = 3,
        grid_size: int = 6,
        enc_dim: int = 32,
        dt: float = 0.1,
        sim_substeps: int = 4,
        anchor_stiffness: float = 4.0,
        pair_stiffness: float = 2.0,
        pair_rest_length: float = 0.5,
        damping: float = 0.3,
        radius: float = 0.12,
        restitution: float = 0.9,
        action_gain: float = 4.0,
        action_smoothness: float = 0.9,
        action_scale: float = 0.5,
        init_speed: float = 0.5,
        blob_sigma: float = 0.25,
        feature_noise: float = 0.0,
        feature_seed: int = 1234,
    ):
        if split not in SPLIT_SEED_OFFSETS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        self.config: Dict[str, Any] = {k: v for k, v in locals().items() if k not in ("self", "split")}
        self.split = split
        self.num_trajectories = num_trajectories
        self.seq_len = seq_len
        self.num_entities = num_entities
        self.enc_dim = enc_dim
        self.num_patches = grid_size * grid_size
        self.dt = dt
        self.sim_substeps = sim_substeps
        self.anchor_stiffness = anchor_stiffness
        self.pair_stiffness = pair_stiffness
        self.pair_rest_length = pair_rest_length
        self.damping = damping
        self.radius = radius
        self.restitution = restitution
        self.action_gain = action_gain
        self.blob_sigma = blob_sigma
        self.feature_noise = feature_noise
        self.base_seed = seed + SPLIT_SEED_OFFSETS[split]

        feat_rng = np.random.default_rng(feature_seed)
        self._entity_emb = feat_rng.normal(0.0, 1.0, (num_entities, enc_dim))
        self._background = feat_rng.normal(0.0, 0.3, (enc_dim,))
        axis = np.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
        self._centers = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)

        rng = np.random.default_rng(self.base_seed)
        limit = 1.0 - radius
        anchors = rng.uniform(-0.6, 0.6, (num_trajectories, num_entities, 2))
        for _ in range(1000):
            crowded = self._min_pair_distance(anchors) < 3.0 * radius
            if not crowded.any():
                break
            anchors[crowded] = rng.uniform(-0.6, 0.6, (int(crowded.sum()), num_entities, 2))
        else:
            raise ValueError("could not place the anchors without overlap; lower radius or num_entities")
        pos0 = np.clip(anchors + rng.normal(0.0, 0.1, anchors.shape), -limit, limit)
        # Start from the anchor wherever the jitter made two discs overlap.
        overlapping = self._min_pair_distance(pos0) < 2.0 * radius
        pos0[overlapping] = anchors[overlapping]
        vel0 = rng.normal(0.0, init_speed, anchors.shape)
        actions = np.empty((num_trajectories, seq_len - 1, self.action_dim))
        innovation = action_scale * np.sqrt(1.0 - action_smoothness**2)
        act = rng.normal(0.0, action_scale, (num_trajectories, self.action_dim))
        for t in range(seq_len - 1):
            actions[:, t] = act
            act = action_smoothness * act + innovation * rng.normal(size=act.shape)
        actions = np.clip(actions, -1.0, 1.0)

        pos, vel = self._integrate(pos0, vel0, anchors, actions)
        self.anchors = anchors.astype(np.float32)
        self.actions = actions.astype(np.float32)
        self.pos = pos.astype(np.float32)
        self.vel = vel.astype(np.float32)

    @staticmethod
    def _min_pair_distance(pos: np.ndarray) -> np.ndarray:
        """Smallest centre distance between two discs, per trajectory ``(M,)``."""
        dist = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=-1)
        dist = dist + np.where(np.eye(pos.shape[1], dtype=bool), np.inf, 0.0)
        return dist.min(axis=(1, 2))

    def _step(self, pos: np.ndarray, vel: np.ndarray, anchors: np.ndarray, action: np.ndarray):
        h = self.dt / self.sim_substeps
        limit = 1.0 - self.radius
        n = self.num_entities
        for _ in range(self.sim_substeps):
            force = -self.anchor_stiffness * (pos - anchors) - self.damping * vel
            if n > 1 and self.pair_stiffness > 0:
                d = pos[:, 1:] - pos[:, :-1]
                dist = np.linalg.norm(d, axis=-1, keepdims=True)
                pull = self.pair_stiffness * (dist - self.pair_rest_length) * d / np.maximum(dist, 1e-8)
                force[:, :-1] += pull
                force[:, 1:] -= pull
            force[:, 0] += self.action_gain * action
            vel = vel + h * force
            pos = pos + h * vel

            for i in range(n):
                for j in range(i + 1, n):
                    d = pos[:, j] - pos[:, i]
                    dist = np.linalg.norm(d, axis=-1)
                    normal = d / np.maximum(dist, 1e-8)[:, None]
                    overlap = 2.0 * self.radius - dist
                    hit = overlap > 0
                    closing = ((vel[:, j] - vel[:, i]) * normal).sum(-1)
                    impulse = np.where(hit & (closing < 0), -0.5 * (1.0 + self.restitution) * closing, 0.0)
                    vel[:, i] -= impulse[:, None] * normal
                    vel[:, j] += impulse[:, None] * normal
                    push = np.where(hit, 0.5 * overlap, 0.0)[:, None] * normal
                    pos[:, i] -= push
                    pos[:, j] += push

            for sign in (1.0, -1.0):
                out = sign * pos > limit
                pos = np.where(out, 2.0 * sign * limit - pos, pos)
                vel = np.where(out, -self.restitution * vel, vel)
        return pos, vel

    def _integrate(self, pos0: np.ndarray, vel0: np.ndarray, anchors: np.ndarray, actions: np.ndarray):
        """``actions`` ``(M, H, 2)`` -> ``pos``, ``vel`` of shape ``(M, H + 1, N, 2)``."""
        pos, vel = pos0.copy(), vel0.copy()
        pos_seq, vel_seq = [pos], [vel]
        for t in range(actions.shape[1]):
            pos, vel = self._step(pos, vel, anchors, actions[:, t])
            pos_seq.append(pos)
            vel_seq.append(vel)
        return np.stack(pos_seq, axis=1), np.stack(vel_seq, axis=1)

    def render(self, pos: np.ndarray) -> np.ndarray:
        """Positions ``(..., N, 2)`` -> noise-free patch features ``(..., P, D_enc)``."""
        sq_dist = ((pos[..., None, :, :] - self._centers[:, None, :]) ** 2).sum(-1)
        weight = np.exp(-sq_dist / (2.0 * self.blob_sigma**2))
        return np.tanh(weight @ self._entity_emb + self._background).astype(np.float32)

    def simulate(self, pos0, vel0, anchors, actions) -> Dict[str, torch.Tensor]:
        """Runs the true dynamics from a given state under ``actions`` ``(B, H, 2)``.

        Returns ``obs`` ``(B, H + 1, P, D_enc)`` and ``pos`` / ``vel`` ``(B, H + 1, N, 2)``;
        frame 0 is the given state. Actions are clipped to ``[-1, 1]`` and no feature noise
        is added.
        """
        pos, vel = self._integrate(
            _as_float64(pos0), _as_float64(vel0), _as_float64(anchors), np.clip(_as_float64(actions), -1.0, 1.0)
        )
        return {
            "obs": torch.from_numpy(self.render(pos)),
            "pos": torch.from_numpy(pos.astype(np.float32)),
            "vel": torch.from_numpy(vel.astype(np.float32)),
        }

    def __len__(self) -> int:
        return self.num_trajectories

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        obs = self.render(self.pos[idx].astype(np.float64))
        if self.feature_noise > 0:
            noise_rng = np.random.default_rng([self.base_seed, int(idx)])
            obs = obs + noise_rng.normal(0.0, self.feature_noise, obs.shape).astype(np.float32)
        return {
            "obs": torch.from_numpy(obs),
            "actions": torch.from_numpy(self.actions[idx]),
            "pos": torch.from_numpy(self.pos[idx]),
            "vel": torch.from_numpy(self.vel[idx]),
            "anchors": torch.from_numpy(self.anchors[idx]),
        }


class TrajectoryFeatureDataset(Dataset):
    """Windows over pre-extracted encoder features stored in a ``.pt`` / ``.pth`` / ``.npz`` file.

    The file holds a dict with ``obs`` (or ``features``) ``(N, T, P, D_enc)`` and ``actions``
    ``(N, T - 1, A)`` or ``(N, T, A)`` (a trailing action is dropped), plus optional ``pos``
    and ``vel`` ``(N, T, ...)``. Whole trajectories are assigned to splits by a permutation
    that depends only on ``split_seed``, so the three splits never share a trajectory.
    """

    def __init__(
        self,
        path: str,
        split: str = "train",
        seq_len: int = 8,
        stride: Optional[int] = None,
        split_fractions: Sequence[float] = (0.8, 0.1, 0.1),
        split_seed: int = 0,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        raw = self._load(path)
        obs = raw.get("obs", raw.get("features"))
        if obs is None or "actions" not in raw:
            raise KeyError(f"{path} must contain 'obs' (or 'features') and 'actions'")
        obs = torch.as_tensor(obs).float()
        actions = torch.as_tensor(raw["actions"]).float()
        if obs.dim() != 4 or actions.dim() != 3 or actions.shape[0] != obs.shape[0]:
            raise ValueError(
                f"expected obs (N, T, P, D_enc) and actions (N, T - 1, A), got "
                f"{tuple(obs.shape)} and {tuple(actions.shape)}"
            )
        num_traj, total = obs.shape[:2]
        if actions.shape[1] not in (total, total - 1):
            raise ValueError(f"actions need T - 1 or T steps for T={total}, got {actions.shape[1]}")
        if seq_len > total:
            raise ValueError(f"seq_len={seq_len} is longer than the stored trajectories (T={total})")

        order = np.random.default_rng(split_seed).permutation(num_traj)
        n_train = int(round(split_fractions[0] * num_traj))
        n_val = int(round(split_fractions[1] * num_traj))
        bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, num_traj)}
        start, stop = bounds[split]
        self.traj_ids = sorted(int(i) for i in order[start:stop])
        if not self.traj_ids:
            raise ValueError(f"split {split!r} is empty for {num_traj} trajectories")

        self.split = split
        self.seq_len = seq_len
        self.obs = obs
        self.actions = actions[:, : total - 1]
        self.extras = {k: torch.as_tensor(raw[k]).float() for k in ("pos", "vel") if k in raw}
        self.enc_dim = obs.shape[-1]
        self.num_patches = obs.shape[-2]
        self.action_dim = actions.shape[-1]
        stride = stride or (1 if split == "train" else seq_len)
        self.index = [(i, s) for i in self.traj_ids for s in range(0, total - seq_len + 1, stride)]

    @staticmethod
    def _load(path: str) -> Dict[str, Any]:
        suffix = Path(path).suffix.lower()
        if suffix == ".npz":
            with np.load(path) as data:
                return {k: data[k] for k in data.files}
        if suffix in (".pt", ".pth"):
            return torch.load(path, map_location="cpu", weights_only=True)
        raise ValueError(f"unsupported file type {suffix!r}; use .pt, .pth or .npz")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        traj, start = self.index[idx]
        stop = start + self.seq_len
        item = {"obs": self.obs[traj, start:stop], "actions": self.actions[traj, start : stop - 1]}
        for key, value in self.extras.items():
            item[key] = value[traj, start:stop]
        return item


def build_dataset(
    split: str,
    seq_len: int,
    data_path: Optional[str] = None,
    synthetic: bool = False,
    seed: int = 0,
    num_trajectories: Optional[int] = None,
    synthetic_kwargs: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Disk features when ``data_path`` is given, otherwise the synthetic physics data."""
    if data_path:
        return TrajectoryFeatureDataset(data_path, split=split, seq_len=seq_len)
    if not synthetic:
        raise ValueError("pass --data_path or --synthetic")
    kwargs = dict(synthetic_kwargs or {})
    kwargs.update(seq_len=seq_len, seed=seed)
    kwargs["num_trajectories"] = num_trajectories or DEFAULT_SYNTHETIC_TRAJECTORIES[split]
    return SyntheticPhysicsDataset(split=split, **kwargs)


def collate_trajectories(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stacks trajectory dicts, cropping time-indexed entries to the shortest sequence."""
    steps = min(item["obs"].shape[0] for item in batch)
    lengths = {"obs": steps, "pos": steps, "vel": steps, "proprio": steps, "actions": steps - 1}
    out = {}
    for key in batch[0]:
        values = [item[key] for item in batch]
        if key in lengths:
            values = [v[: lengths[key]] for v in values]
        out[key] = torch.stack(values, dim=0)
    return out
