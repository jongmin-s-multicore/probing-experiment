"""cloth-sim (ACWM-Phys format) data for experiment 026: episode selection, action statistics, decoded-frame cache, clips.

Data layout (``$DATASET_DIR/cloth_sim``, as ``huggingface-cli download --repo-type dataset hanbin5/cloth-sim``)::

    <split>/episode_%05d.mp4      512 x 512, 65 frames
    <split>/metadata.pt           list of dicts: video_path, actions (64, 8) float, length (65), ...
    splits: {a026,a040,a060,a080,ind,a125,a160,a200,a248}_{train,test}

Which training episodes are DINO-WM's ``mid4`` episodes
-------------------------------------------------------
thread0 branch ``hanbin5/ood-pull`` (``ood_pull/results/lab/cloth_mid4_seeds03/run_train.sh``, ``cloth_mid4_longer``,
``cloth_multisize/run_stage1.sh``) trains mid4 with ``predictor_multi.py --base_train none --extra_split
a060_train,a080_train,a125_train,a160_train --extra_train all:mod40=0.1.2....18``. ``pick`` (predictor_long.py) reads the
episode number as the first digit run after the last ``episode`` in the file name and keeps the episode when
``number % 40`` is in ``{0, ..., 18}``. That is 19 of 40 residues = 950 of each split's 2,000 episodes (the checkpoint
README says "950 each"). :func:`select_episodes` is that rule.

Frames are cached as uint8 ``image_size x image_size`` (the resize of thread0's ``default_transform``, i.e. the float image
/ 255 through a bilinear antialiased resize, then rounded to uint8) in the container format of ``frame_cache.py``.
Everything downstream reads the cache, so LeHami and the DINO-WM extraction see the same pixels.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import frame_cache as fc

SEQ_FRAMES = 65
N_ACTIONS = 64


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ------------------------------------------------------------------------------------------------ selection


def episode_number(name: str) -> int:
    """As ``pick`` in predictor_long.py: the first digit run after the last 'episode' of the file name."""
    return int(re.search(r"(\d+)", name.split("episode")[-1]).group(1))


def load_metadata(split_dir: Path) -> List[Dict[str, Any]]:
    return torch.load(Path(split_dir) / "metadata.pt", map_location="cpu", weights_only=True)


def meta_numbers(meta: Sequence[Dict[str, Any]]) -> List[int]:
    return [episode_number(Path(e["video_path"]).name) for e in meta]


def select_episodes(numbers: Sequence[int], residues: Sequence[int], modulus: int) -> List[int]:
    """Positions (in metadata order) of the episodes whose number % modulus is in ``residues``."""
    keep = {int(r) for r in residues}
    return [i for i, n in enumerate(numbers) if n % modulus in keep]


def action_stats(meta: Sequence[Dict[str, Any]], dims: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean and std (+1e-6) of the selected action dims over the episodes of ``meta``, as ``ACWMPhysDataset`` computes
    them (``torch.cat(actions).mean(0)``, ``.std(0) + 1e-6``)."""
    allv = torch.cat([e["actions"][:, list(dims)].float() for e in meta])
    return allv.mean(0), allv.std(0) + 1e-6


def normalized_actions(entry: Dict[str, Any], dims: Sequence[int], mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (entry["actions"][:, list(dims)].float() - mean) / std


def chunk_actions(actions: torch.Tensor, frameskip: int, start: int, n: int) -> torch.Tensor:
    """``n`` action chunks of ``frameskip`` consecutive actions from ``start`` -> ``(n, frameskip * dims)`` (thread0's
    ``(n f) d -> n (f d)``)."""
    return actions[start : start + n * frameskip].reshape(n, -1)


PROPRIO_SOURCES = ("cumulative_action",)


def cumulative_action(entry: Dict[str, Any], dims: Sequence[int]) -> torch.Tensor:
    """The stand-in proprio of an episode, ``(65, n_dims)``: row ``t`` is the sum of the raw (not normalised) actions
    of ``dims`` applied before frame ``t``, so row 0 is zero for every episode. Only ``entry["actions"]`` is read."""
    raw = entry["actions"][:, list(dims)].float()
    return torch.cat([raw.new_zeros(1, raw.shape[1]), raw.cumsum(dim=0)])


def proprio_stats(meta: Sequence[Dict[str, Any]], dims: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean and std (+1e-6) of ``cumulative_action`` over all frames of the episodes of ``meta`` (as ``action_stats``)."""
    allv = torch.cat([cumulative_action(e, dims) for e in meta])
    return allv.mean(0), allv.std(0) + 1e-6


# ------------------------------------------------------------------------------------------------ the plan: who is needed


def split_name(level: str, part: str) -> str:
    return f"{level}_{part}"


class Plan:
    """All episode lists of the experiment, derived from the metadata and the config's ``data`` section.

    ``train[level]``  episode numbers, in metadata order, of the DINO-WM mid4 selection of ``<level>_train``
    ``val[level]``    held-out episodes of the same split (not in the selection), used for LeHami's validation loss
    ``probe[level]``  the first ``probe_train_per_level`` of ``train[level]`` (probe-training rows)
    ``test[level]``   the first ``test_per_level`` episodes of ``<level>_test``

    With ``proprio: {source: cumulative_action}`` in the data section the plan also has the proprio statistics
    (``proprio_mean`` / ``proprio_std`` over ``action_stats_split``, ``proprio_dim``) and ``proprio_of``. Without the
    key nothing of this is computed and ``proprio_dim`` is 0.
    """

    def __init__(self, data_cfg: Dict[str, Any], root: Optional[Path] = None):
        self.cfg = data_cfg
        self.root = Path(root if root is not None else data_cfg["root"])
        sel = data_cfg["select"]
        lim = data_cfg.get("limit") or {}
        self.levels = list(data_cfg["levels"])
        self.train_levels = list(data_cfg["train_levels"])
        self.meta: Dict[str, List[Dict[str, Any]]] = {}
        self._index: Dict[str, Dict[int, int]] = {}
        self.train: Dict[str, List[int]] = {}
        self.val: Dict[str, List[int]] = {}
        self.probe: Dict[str, List[int]] = {}
        self.test: Dict[str, List[int]] = {}
        for level in self.train_levels:
            meta = self._meta(split_name(level, "train"))
            nums = meta_numbers(meta)
            pos = select_episodes(nums, sel["residues"], sel["modulus"])
            chosen = [nums[i] for i in pos]
            if sel.get("expected_per_level") and not lim.get("train_per_level") and len(chosen) != sel["expected_per_level"]:
                raise ValueError(f"{level}_train: the mid4 rule selects {len(chosen)} episodes, expected {sel['expected_per_level']}")
            held = [nums[i] for i in select_episodes(nums, data_cfg["val"]["residues"], sel["modulus"])]
            if lim.get("train_per_level"):
                chosen = chosen[: lim["train_per_level"]]
            if lim.get("val_per_level") is not None:
                held = held[: lim["val_per_level"]]
            self.train[level], self.val[level] = chosen, held
            self.probe[level] = chosen[: lim.get("probe_train_per_level", data_cfg["probe_train_per_level"])]
        for level in self.levels:
            nums = meta_numbers(self._meta(split_name(level, "test")))
            self.test[level] = nums[: lim.get("test_per_level", data_cfg["test_per_level"])]
        self.stats_meta = self._meta(data_cfg["action_stats_split"])
        self.action_mean, self.action_std = action_stats(self.stats_meta, data_cfg["action_dims"])
        self.proprio_dim = 0
        self.proprio_mean: Optional[torch.Tensor] = None
        self.proprio_std: Optional[torch.Tensor] = None
        proprio_cfg = data_cfg.get("proprio")
        if proprio_cfg:
            if proprio_cfg.get("source") not in PROPRIO_SOURCES:
                raise ValueError(f"data.proprio.source must be one of {PROPRIO_SOURCES}, got {proprio_cfg.get('source')!r}")
            self.proprio_dim = len(data_cfg["action_dims"])
            self.proprio_mean, self.proprio_std = proprio_stats(self.stats_meta, data_cfg["action_dims"])

    def _meta(self, split: str) -> List[Dict[str, Any]]:
        if split not in self.meta:
            self.meta[split] = load_metadata(self.root / split)
        return self.meta[split]

    def _entry(self, split: str, number: int) -> Dict[str, Any]:
        meta = self._meta(split)
        if split not in self._index:
            self._index[split] = {n: i for i, n in enumerate(meta_numbers(meta))}
        return meta[self._index[split][number]]

    def actions_of(self, split: str, number: int) -> torch.Tensor:
        """Normalised actions ``(64, n_dims)`` of an episode of a split."""
        return normalized_actions(self._entry(split, number), self.cfg["action_dims"], self.action_mean, self.action_std)

    def proprio_of(self, split: str, number: int) -> torch.Tensor:
        """Normalised proprio ``(65, n_dims)`` of an episode of a split (``cumulative_action``; one row per frame)."""
        if not self.proprio_dim:
            raise ValueError("the data section has no 'proprio'")
        raw = cumulative_action(self._entry(split, number), self.cfg["action_dims"])
        return (raw - self.proprio_mean) / self.proprio_std

    def needed(self) -> Dict[str, List[int]]:
        """``{split: episode numbers}`` the frame cache has to contain (train + val of the training sizes, tests)."""
        need: Dict[str, List[int]] = {}
        for level in self.train_levels:
            need[split_name(level, "train")] = sorted(set(self.train[level]) | set(self.val[level]))
        for level in self.levels:
            need[split_name(level, "test")] = sorted(self.test[level])
        return need

    def rows(self) -> Tuple[List[Dict[str, Any]], int]:
        """Probe rows: probe-training rows first (``part: train``), then test rows (``part: test``), and the number of
        training rows. Each row: part, level, split, number, nominal_log_area, role."""
        roles = level_roles(self.cfg)
        ratio = self.cfg["area_ratio"]
        rows: List[Dict[str, Any]] = []
        for level in self.train_levels:
            for n in self.probe[level]:
                rows.append({"part": "train", "level": level, "split": split_name(level, "train"), "number": n,
                             "nominal_log_area": float(np.log(ratio[level])), "role": roles[level]})
        n_train = len(rows)
        for level in self.levels:
            for n in self.test[level]:
                rows.append({"part": "test", "level": level, "split": split_name(level, "test"), "number": n,
                             "nominal_log_area": float(np.log(ratio[level])), "role": roles[level]})
        return rows, n_train


def level_roles(data_cfg: Dict[str, Any]) -> Dict[str, str]:
    """trained = the training sizes; interp = untrained sizes inside their range; extrap = outside it."""
    train = data_cfg["train_levels"]
    ratio = data_cfg["area_ratio"]
    lo, hi = min(ratio[l] for l in train), max(ratio[l] for l in train)
    roles = {}
    for level in data_cfg["levels"]:
        if level in train:
            roles[level] = "trained"
        else:
            roles[level] = "interp" if lo < ratio[level] < hi else "extrap"
    return roles


# ------------------------------------------------------------------------------------------------ frame cache


def decode_resize(video_path: str, image_size: int, frames: Optional[Sequence[int]] = None) -> np.ndarray:
    """mp4 -> uint8 ``(T, image_size, image_size, 3)``: decord decode, /255, bilinear antialiased resize to a square, round.
    (torchvision's ``Resize(224)`` on a float tensor of a square frame is this ``F.interpolate``; ``verify`` checks it.)"""
    import torch.nn.functional as F
    from decord import VideoReader

    reader = VideoReader(str(video_path), num_threads=1)
    idx = list(range(len(reader))) if frames is None else list(frames)
    batch = reader.get_batch(idx)
    arr = batch.asnumpy() if hasattr(batch, "asnumpy") else batch.numpy()
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
    return resize_float(x, image_size)


def resize_float(x: torch.Tensor, image_size: int) -> np.ndarray:
    import torch.nn.functional as F

    if x.shape[-1] != image_size or x.shape[-2] != image_size:
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", antialias=True, align_corners=False)
    out = (x.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return np.ascontiguousarray(out.permute(0, 2, 3, 1).numpy())


def cache_split_dir(cache_dir: str, split: str) -> Path:
    return Path(cache_dir) / split


def manifest_file(cache_dir: str, split: str) -> Path:
    return cache_split_dir(cache_dir, split) / "manifest.json"


def _build_task(task: Tuple[str, str, int, int, int]) -> Tuple[int, int, Optional[str]]:
    video, out, number, image_size, expected = task
    torch.set_num_threads(1)  # one intra-op thread per worker process (the pool has `workers` of them)
    out_path = Path(out)
    if fc._episode_done(out_path, expected) is not None:
        return number, 1, None
    try:
        arr = decode_resize(video, image_size)
        if arr.shape[0] != expected:
            raise ValueError(f"decoded {arr.shape[0]} frames, expected {expected}")
        fc.write_episode_atomic(out_path, arr)
        return number, 0, None
    except Exception as error:  # noqa: BLE001 - reported by the caller
        return number, 2, f"{type(error).__name__}: {error}"


def build_cache(plan: Plan, cache_dir: str, image_size: int, workers: int) -> Dict[str, Any]:
    """Decodes every needed episode once (resumable: finished files are skipped). Writes a manifest per split."""
    from concurrent.futures import ProcessPoolExecutor

    report: Dict[str, Any] = {}
    for split, numbers in plan.needed().items():
        sdir = cache_split_dir(cache_dir, split)
        sdir.mkdir(parents=True, exist_ok=True)
        tasks = [(str(plan.root / split / f"episode_{n:05d}.mp4"), str(fc.ep_file(sdir, n)), n, image_size, SEQ_FRAMES) for n in numbers]
        built = skipped = 0
        errors: List[str] = []
        if workers <= 1:
            results = map(_build_task, tasks)
        else:
            # spawn, not fork: the parent has already run torch (metadata.pt), and forked children deadlocked in
            # F.interpolate on the inherited OpenMP state (pod 2026-12-05: 8 workers at 0% CPU in futex_wait for 38 min).
            import multiprocessing

            pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            results = pool.map(_build_task, tasks, chunksize=8)
        for number, status, error in results:
            built += status == 0
            skipped += status == 1
            if error:
                errors.append(f"{split} episode {number}: {error}")
        if workers > 1:
            pool.shutdown()
        complete = not errors
        manifest = {"split": split, "format": fc.FORMAT, "image_size": image_size, "frames": SEQ_FRAMES,
                    "episodes": numbers, "complete": complete}
        if complete:
            manifest_file(cache_dir, split).write_text(json.dumps(manifest))
        report[split] = {"built": built, "skipped": skipped, "errors": errors[:5], "n_errors": len(errors), "complete": complete}
        log(f"{split}: {len(numbers)} episodes, built {built}, skipped {skipped}, errors {len(errors)}")
    return report


def cache_problems(plan: Plan, cache_dir: str, image_size: int, deep: bool = False) -> List[str]:
    """Problems that would stop a stage that reads the cache: missing manifest, episode file missing/invalid, wrong size."""
    problems: List[str] = []
    for split, numbers in plan.needed().items():
        mpath = manifest_file(cache_dir, split)
        if not mpath.is_file():
            problems.append(f"frame cache for {split} not built ({mpath} missing; python -m lehami.cloth_cache)")
            continue
        manifest = json.loads(mpath.read_text())
        if not manifest.get("complete") or manifest.get("image_size") != image_size:
            problems.append(f"frame cache for {split} incomplete or image_size {manifest.get('image_size')} != {image_size}")
            continue
        have = set(manifest["episodes"])
        absent = [n for n in numbers if n not in have]
        if absent:
            problems.append(f"frame cache for {split} lacks {len(absent)} needed episodes (first {absent[:3]}); rebuild")
            continue
        sdir = cache_split_dir(cache_dir, split)
        check = numbers if deep else numbers[:: max(1, len(numbers) // 20)]
        bad = [n for n in check if fc._episode_done(fc.ep_file(sdir, n), SEQ_FRAMES) is None]
        if bad:
            problems.append(f"frame cache for {split}: {len(bad)} invalid episode files (first {bad[:3]})")
    return problems


class Frames:
    """Random access to cached frames of (split, episode number)."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._caches: Dict[str, fc.EpisodeCache] = {}

    def read(self, split: str, number: int, frames: Sequence[int]) -> np.ndarray:
        if split not in self._caches:
            self._caches[split] = fc.EpisodeCache(str(cache_split_dir(self.cache_dir, split)))
        return self._caches[split].read_np(number, frames)


def to_model_input(frames_u8: np.ndarray) -> torch.Tensor:
    """uint8 ``(..., H, W, 3)`` -> float ``(..., 3, H, W)`` in [-1, 1] (thread0's Normalize([.5]*3, [.5]*3) of an image in [0, 1])."""
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).float() / 255.0
    x = x.permute(*range(x.ndim - 3), x.ndim - 1, x.ndim - 3, x.ndim - 2)
    return (x - 0.5) / 0.5


# ------------------------------------------------------------------------------------------------ training clips


class ClothClips(Dataset):
    """Windows of ``seq_len`` frames at ``frameskip`` spacing from cached episodes, with the action chunk of each step.

    Item: ``{"obs": (seq_len, 3, H, W) float in [-1, 1], "actions": (seq_len - 1, frameskip * n_dims)}``;
    ``actions[j]`` acts between frames ``j`` and ``j + 1``. Every start offset ``0 <= s <= 64 - frameskip * (seq_len - 1)``
    is used (thread0's slicer also uses every offset) unless ``start_stride`` thins them (validation).
    ``with_proprio`` adds ``"proprio": (seq_len, n_dims)``, the plan's proprio at the same frames as ``obs``.
    """

    def __init__(self, plan: Plan, cache_dir: str, entries: Sequence[Tuple[str, int]], seq_len: int, frameskip: int,
                 start_stride: int = 1, with_proprio: bool = False):
        self.frames = Frames(cache_dir)
        self.seq_len, self.frameskip = seq_len, frameskip
        self.entries = list(entries)
        self.actions = [plan.actions_of(split, n) for split, n in self.entries]
        self.proprio = [plan.proprio_of(split, n) for split, n in self.entries] if with_proprio else None
        last = N_ACTIONS - frameskip * (seq_len - 1)
        if last < 0:
            raise ValueError(f"seq_len {seq_len} x frameskip {frameskip} does not fit in {N_ACTIONS} actions")
        self.index = [(e, s) for e in range(len(self.entries)) for s in range(0, last + 1, start_stride)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        e, s = self.index[i]
        split, number = self.entries[e]
        idx = [s + self.frameskip * j for j in range(self.seq_len)]
        obs = to_model_input(self.frames.read(split, number, idx))
        item = {"obs": obs, "actions": chunk_actions(self.actions[e], self.frameskip, s, self.seq_len - 1)}
        if self.proprio is not None:
            item["proprio"] = self.proprio[e][idx]
        return item


def collate_clips(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def train_entries(plan: Plan, which: str) -> List[Tuple[str, int]]:
    src = plan.train if which == "train" else plan.val
    return [(split_name(level, "train"), n) for level in plan.train_levels for n in src[level]]
