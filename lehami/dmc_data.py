"""Readers for the DMControl datasets of experiments 040 / 041 (layout: ``lehami/dmc_collect.py``).

* ``DmcEpisodes``: episodes of one split (frames from the lossless container, actions, qpos / qvel, rewards).
* ``LeHamiWindows`` / ``lehami_loaders``: windows ``{"obs": (T, 3, H, W), "actions": (T - 1, A)}`` for ``lehami.train.fit``
  (raw environment actions in [-1, 1]; frames normalised as thread0's ``default_transform``: (x / 255 - 0.5) / 0.5).
* ``DmcTrajDataset`` / ``load_dmc_slice_train_val``: the same data behind the interface of thread0's ``train.Trainer``
  (``env.dataset._target_`` of the DINO-WM config), with thread0's own ``TrajSlicerDataset`` ordering. Actions are
  normalised with the mean / std of the train split (``action_stats``); ``proprio`` is a constant zero column (vision-only).

Importing this module needs only numpy / torch. ``load_dmc_slice_train_val`` imports thread0's ``datasets.traj_dset``
when it is called (thread0 must be on ``sys.path``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .frame_cache import EpisodeCache

META_KEYS = ("actions", "qpos", "qvel", "reward_sum", "reward_last")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(dataset_dir) -> Dict[str, Any]:
    path = Path(dataset_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the data experiment (040 / 041) has not produced its dataset yet")
    return json.loads(path.read_text())


def manifest_info(manifest_path) -> Dict[str, Any]:
    """What an experiment records about its data: the sha256 of the manifest file and of the whole dataset."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    return {"manifest": str(path), "manifest_file_sha256": sha256_file(path), "dataset_sha256": manifest["dataset_sha256"],
            "smoke": bool(manifest.get("smoke")), "episodes": len(manifest["episodes"]),
            "train_episodes": len(manifest["split"]["train"]), "val_episodes": len(manifest["split"]["val"]),
            "acceptance_status": (manifest.get("acceptance") or {}).get("status")}


def normalize_frames(frames_uint8: np.ndarray) -> torch.Tensor:
    """uint8 ``(n, H, W, 3)`` -> float32 ``(n, 3, H, W)`` normalised like thread0's ``default_transform`` at 224 x 224
    (Resize(224) and CenterCrop(224) do nothing to a 224 x 224 frame)."""
    x = torch.from_numpy(np.ascontiguousarray(frames_uint8)).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.5


def to_uint8_frames(normalized: torch.Tensor) -> np.ndarray:
    return ((normalized * 0.5 + 0.5).clamp(0, 1) * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class DmcEpisodes:
    """The episodes of a split (``train`` / ``val`` / ``all``) of a dataset directory, in id order.

    ``limit`` keeps the first ``limit`` episodes of the split (smoke runs). Arrays are memory-mapped."""

    def __init__(self, dataset_dir, split: str = "train", limit: Optional[int] = None):
        self.dir = Path(dataset_dir)
        self.manifest = load_manifest(self.dir)
        ids = sorted(self.manifest["split"]["train"] + self.manifest["split"]["val"]) if split == "all" \
            else sorted(self.manifest["split"][split])
        if limit:
            ids = ids[: int(limit)]
        self.split, self.ids = split, ids
        self.meta = {k: np.load(self.dir / "meta" / f"{k}.npy", mmap_mode="r") for k in META_KEYS}
        self.cache = EpisodeCache(str(self.dir / "frames"))
        self.record_steps = int(self.manifest["layout"]["record_steps"])
        self.num_frames = self.record_steps + 1
        self.action_dim = int(self.manifest["layout"]["action_dim"])
        self.qpos_dim = int(self.manifest["layout"]["qpos_dim"])
        self.domain = self.manifest["env"]["domain"]
        self.dataset_sha256 = self.manifest["dataset_sha256"]

    def __len__(self) -> int:
        return len(self.ids)

    def frames(self, ep_id: int, frames: Sequence[int]) -> np.ndarray:
        return self.cache.read_np(int(ep_id), [int(f) for f in frames])

    def actions(self, ep_id: int) -> np.ndarray:
        return np.asarray(self.meta["actions"][int(ep_id)], dtype=np.float32)

    def qpos(self, ep_id: int) -> np.ndarray:
        return np.asarray(self.meta["qpos"][int(ep_id)], dtype=np.float64)

    def qvel(self, ep_id: int) -> np.ndarray:
        return np.asarray(self.meta["qvel"][int(ep_id)], dtype=np.float64)

    def phase(self, ep_id: int) -> str:
        return self.manifest["episodes"][int(ep_id)]["phase"]


def action_stats(dataset_dir) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean and std (per action dim) of the actions of the TRAIN split of the whole dataset."""
    train = DmcEpisodes(dataset_dir, "train")
    a = np.concatenate([train.actions(i) for i in train.ids]).astype(np.float64)
    return torch.tensor(a.mean(0), dtype=torch.float32), torch.tensor(a.std(0).clip(min=1e-6), dtype=torch.float32)


# ---------------------------------------------------------------------------------------------- LeHami


class LeHamiWindows(Dataset):
    """Windows of ``seq_len`` consecutive frames (and the ``seq_len - 1`` actions between them) of the split."""

    def __init__(self, dataset_dir, split: str, seq_len: int, stride: Optional[int] = None, limit: Optional[int] = None):
        self.episodes = DmcEpisodes(dataset_dir, split, limit)
        if seq_len < 2 or seq_len > self.episodes.num_frames:
            raise ValueError(f"seq_len {seq_len} does not fit episodes of {self.episodes.num_frames} frames")
        self.seq_len = seq_len
        stride = stride or (1 if split == "train" else seq_len)
        last = self.episodes.num_frames - seq_len
        self.index = [(i, s) for i in self.episodes.ids for s in range(0, last + 1, stride)]
        self.action_dim = self.episodes.action_dim

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep, start = self.index[idx]
        frames = normalize_frames(self.episodes.frames(ep, range(start, start + self.seq_len)))
        actions = torch.from_numpy(self.episodes.actions(ep)[start:start + self.seq_len - 1].copy())
        return {"obs": frames, "actions": actions}


def lehami_loaders(dataset_dir, seq_len: int, batch_size: int, num_workers: int,
                   limit: Optional[Dict[str, int]] = None) -> Tuple[DataLoader, DataLoader]:
    limit = limit or {}
    train = LeHamiWindows(dataset_dir, "train", seq_len, limit=limit.get("train_episodes"))
    val = LeHamiWindows(dataset_dir, "val", seq_len, limit=limit.get("val_episodes"))
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=len(train) > batch_size, **kw),
            DataLoader(val, batch_size=batch_size, shuffle=False, **kw))


def lehami_eval_loader(dataset_dir, seq_len: int, batch_size: int, num_workers: int, split: str = "val",
                       limit: Optional[int] = None) -> DataLoader:
    return DataLoader(LeHamiWindows(dataset_dir, split, seq_len, limit=limit), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers)


# ---------------------------------------------------------------------------------------------- thread0 (DINO-WM)


class DmcTrajDataset(Dataset):
    """One split as thread0's ``TrajDataset`` (``get_frames`` -> ``(obs, act, state, info)``)."""

    def __init__(self, dataset_dir, split: str, transform=None, normalize_action: bool = True,
                 limit: Optional[int] = None):
        self.episodes = DmcEpisodes(dataset_dir, split, limit)
        self.transform = transform
        e = self.episodes
        self.action_dim, self.proprio_dim = e.action_dim, 1
        self.state_dim = 2 * e.qpos_dim
        mean, std = action_stats(dataset_dir) if normalize_action else (torch.zeros(e.action_dim), torch.ones(e.action_dim))
        self.action_mean, self.action_std = mean, std
        self.state_mean, self.state_std = torch.zeros(self.state_dim), torch.ones(self.state_dim)
        self.proprio_mean, self.proprio_std = torch.zeros(1), torch.ones(1)
        # normalised actions, one row per frame (the last row is a padding row: no action follows the last frame)
        self.actions: List[torch.Tensor] = []
        for i in e.ids:
            a = torch.from_numpy(e.actions(i).copy())
            a = torch.cat([a, torch.zeros(1, e.action_dim)], dim=0)
            self.actions.append((a - mean) / std)

    def get_seq_length(self, idx: int) -> int:
        return self.episodes.num_frames

    def get_all_actions(self) -> torch.Tensor:
        return torch.cat([a[:-1] for a in self.actions], dim=0)

    def get_frames(self, idx: int, frames):
        ep = self.episodes.ids[idx]
        frames = [int(f) for f in frames]
        image = torch.from_numpy(self.episodes.frames(ep, frames)).permute(0, 3, 1, 2).float() / 255.0
        if self.transform:
            image = self.transform(image)
        qpos, qvel = self.episodes.qpos(ep), self.episodes.qvel(ep)
        state = torch.from_numpy(np.concatenate([qpos, qvel], axis=-1)[frames]).float()
        proprio = torch.zeros(len(frames), 1)
        return {"visual": image, "proprio": proprio}, self.actions[idx][frames], state, {}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.episodes.ids)


def load_dmc_slice_train_val(transform, n_rollout=None, data_path=None, normalize_action=True, split_ratio=None,
                             num_hist=0, num_pred=0, frameskip=0, with_velocity=True, limit_train=None, limit_val=None):
    """``hydra.utils.call(cfg.env.dataset, num_hist=..., num_pred=..., frameskip=...)`` of thread0's trainer:
    returns ``(datasets, traj_dsets)`` with keys ``train`` / ``valid``. ``split_ratio`` is ignored (the split is the
    manifest's); ``n_rollout`` / ``limit_*`` keep the first episodes of each split (smoke runs)."""
    from datasets.traj_dset import TrajSlicerDataset  # thread0

    class _Slicer(TrajSlicerDataset):
        """thread0's slicer, reading only the frames of the window (the original decodes whole episodes first)."""

        def __getitem__(self, idx):
            from einops import rearrange

            i, start, end = (int(v) for v in self.slices[idx])
            obs, _, state, _ = self.dataset.get_frames(i, range(start, end, self.frameskip))
            act = self.dataset.actions[i][start:end]
            act = rearrange(act, "(n f) d -> n (f d)", n=self.num_frames)
            return obs, act, state

    ltr = limit_train or n_rollout
    lva = limit_val or n_rollout
    train = DmcTrajDataset(data_path, "train", transform, normalize_action, ltr)
    val = DmcTrajDataset(data_path, "val", transform, normalize_action, lva)
    num_frames = num_hist + num_pred
    return ({"train": _Slicer(train, num_frames, frameskip), "valid": _Slicer(val, num_frames, frameskip)},
            {"train": train, "valid": val})
