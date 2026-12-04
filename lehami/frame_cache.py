"""Decoded-frame cache for the PushT data path (speed only; the tensors handed to the model do not change).

Why: ``thread0/datasets/pusht_dset.py::PushTDataset.get_frames`` opens a decord ``VideoReader`` and decodes the
whole episode for EVERY sample (``__getitem__`` asks for ``range(seq_length)``, ``TrajSlicerDataset`` then keeps a
few frames) and then runs the image transform on all of them. On a CPU-limited pod this is the bottleneck.

What: every episode is decoded once, with the very same decord call (``VideoReader(path, num_threads=1)
.get_batch(range(T))``), and stored in ONE file ``<dir>/<split>/ep_<idx>.zfr``: every frame (raw uint8 ``(H, W, 3)``
bytes) compressed on its own with ``zlib.compress(frame.tobytes(), 1)`` (lossless; PushT frames compress ~27x), the
compressed frames concatenated, preceded by a small header and an int64 offsets array (``T + 1`` entries). At run time
a frame is read with ``os.pread`` (header + offsets + only the bytes of the requested frames), ``zlib.decompress`` and
``np.frombuffer(...).reshape(H, W, 3)``; nothing is mapped or cached in the process, so DataLoader workers share only
the OS page cache. The dataset then applies the same ``/ 255.0``, ``T H W C -> T C H W`` and transform as thread0.
Only the frames that the slice needs are decompressed and transformed (the transform is per frame; ``verify`` checks
the equality on real data).

thread0 is not edited: ``attach`` wraps the slice datasets (``CachedSlices``) and replaces ``PushTDataset.get_frames``
at class level (for data directories that were registered only) from here.

Build / verify::

    python -m lehami.frame_cache --config experiments/024_lehami_pusht_rope/config.yaml --dataset pusht [--workers N]
    python -m lehami.frame_cache --config ... --dataset pusht --verify 200
    python -m lehami.frame_cache --config ... --dataset pusht --dry-run        # projection only

Layout (``<dir>`` = ``frame_cache.dir``): ``<dir>/<split>/ep_<idx:06d>.zfr`` and ``<dir>/<split>/manifest.json``
(written last; ``complete: true`` only when every episode exists). ``split`` is the directory name under the data
path (``train``, ``val``). Episode files are written to ``*.tmp.<pid>`` and renamed, so a killed build leaves only
whole files and is resumed by running the same command again.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FORMAT = 2
COMPRESSION = "zlib-level1-per-frame"
ZLIB_LEVEL = 1
MAGIC = b"LHFRMC02"
HEADER_FMT = "<8sqqqq"  # magic, T, H, W, C ; then (T + 1) int64 offsets ; then the payload
HEADER_BYTES = struct.calcsize(HEADER_FMT)
SAFETY = 1.5  # refusal factor on the estimated remaining size
SPLIT_OF = {"train": "train", "valid": "val"}  # thread0 loader key -> directory name


def log(message: str) -> None:
    print(f"[frame_cache {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ------------------------------------------------------------------------------------------------ settings / paths


def settings(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``spec["frame_cache"]`` with ``$VAR`` expanded, or None when the switch is absent / null / disabled."""
    raw = spec.get("frame_cache")
    if not raw:
        return None
    from .benchmarks import expand_env

    cfg = expand_env(dict(raw))
    if not cfg.get("dir"):
        raise KeyError("frame_cache needs a 'dir'")
    return {"dir": str(cfg["dir"]), "required": bool(cfg.get("required", True))}


def ep_file(split_dir: Path, idx: int) -> Path:
    return Path(split_dir) / f"ep_{int(idx):06d}.zfr"


def source_video(data_path: Path, split: str, idx: int) -> Path:
    return Path(data_path) / split / "obses" / f"episode_{int(idx):03d}.mp4"  # as PushTDataset.get_frames


def read_seq_lengths(data_path: Path, split: str) -> List[int]:
    with open(Path(data_path) / split / "seq_lengths.pkl", "rb") as handle:
        return [int(x) for x in pickle.load(handle)]


def cpu_quota() -> int:
    """CPUs this process may use: cgroup quota (v2 ``cpu.max`` / v1 cfs) floored, capped by the affinity mask."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    quota = None
    try:
        text = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if text and text[0] != "max":
            quota = float(text[0]) / float(text[1])
    except (OSError, ValueError, IndexError):
        try:
            q = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            p = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0:
                quota = q / p
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, int(quota))
    return max(1, n)


# ------------------------------------------------------------------------------------------------ decoding


def decode_episode(video_path: str, num_frames: int) -> np.ndarray:
    """The frames thread0 decodes for a whole episode: ``get_batch(range(T))`` as uint8 ``(T, H, W, 3)``.

    Does not touch decord's global bridge (thread0 sets it to torch at import)."""
    from decord import VideoReader

    reader = VideoReader(str(video_path), num_threads=1)
    batch = reader.get_batch(range(num_frames))
    arr = batch.asnumpy() if hasattr(batch, "asnumpy") else batch.numpy()
    return np.ascontiguousarray(arr)


def decode_frames(video_path: str, frames: Sequence[int]) -> np.ndarray:
    """The reference for arbitrary frame lists: ``get_batch(frames)`` exactly as ``PushTDataset.get_frames``."""
    from decord import VideoReader

    reader = VideoReader(str(video_path), num_threads=1)
    batch = reader.get_batch(frames)
    arr = batch.asnumpy() if hasattr(batch, "asnumpy") else batch.numpy()
    return np.ascontiguousarray(arr)


def frame_size(video_path: str) -> Tuple[int, int, int, int]:
    """``(num_frames_in_file, H, W, C)`` of a video (decord)."""
    from decord import VideoReader

    reader = VideoReader(str(video_path), num_threads=1)
    h, w, c = reader[0].shape
    return len(reader), int(h), int(w), int(c)


def pack_episode(arr: np.ndarray) -> bytes:
    """Container bytes of a uint8 ``(T, H, W, C)`` array: header, int64 offsets (T + 1), zlib-compressed frames."""
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[0] < 1:
        raise ValueError(f"expected uint8 (T>=1, H, W, C), got {arr.dtype} {arr.shape}")
    blobs = [zlib.compress(np.ascontiguousarray(frame).tobytes(), ZLIB_LEVEL) for frame in arr]
    offsets = np.zeros(len(blobs) + 1, dtype="<i8")
    offsets[1:] = np.cumsum([len(b) for b in blobs])
    t, h, w, c = arr.shape
    return struct.pack(HEADER_FMT, MAGIC, t, h, w, c) + offsets.tobytes() + b"".join(blobs)


def write_episode_atomic(path: Path, arr: np.ndarray) -> int:
    """Writes the container to a tmp file, fsyncs, renames. Returns the file size."""
    data = pack_episode(arr)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return len(data)


def read_header(fd: int) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """``((T, H, W, C), offsets)`` of an open episode file; raises ValueError if it is not a valid container."""
    head = os.pread(fd, HEADER_BYTES, 0)
    if len(head) != HEADER_BYTES:
        raise ValueError("truncated header")
    magic, t, h, w, c = struct.unpack(HEADER_FMT, head)
    if magic != MAGIC or t < 1 or min(h, w, c) < 1:
        raise ValueError("bad magic or shape")
    raw = os.pread(fd, (t + 1) * 8, HEADER_BYTES)
    if len(raw) != (t + 1) * 8:
        raise ValueError("truncated offsets")
    offsets = np.frombuffer(raw, dtype="<i8")
    if offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("bad offsets")
    return (t, h, w, c), offsets


def _episode_done(path: Path, num_frames: int) -> Optional[Tuple[int, ...]]:
    """The shape of an existing, structurally valid episode file with the expected frame count, else None."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        shape, offsets = read_header(fd)
        if shape[0] != num_frames or os.fstat(fd).st_size != HEADER_BYTES + (shape[0] + 1) * 8 + int(offsets[-1]):
            return None
        return shape
    except (ValueError, OSError):
        return None
    finally:
        os.close(fd)


def _build_one(task: Tuple[str, str, int, int]) -> Tuple[str, int, int, Optional[List[int]], Optional[str]]:
    """Worker: ``(video, out_file, idx, T)`` -> ``(out_file, idx, status 0=built/1=skipped/2=error, shape, error)``."""
    video, out, idx, num_frames = task
    out_path = Path(out)
    shape = _episode_done(out_path, num_frames)
    if shape is not None:
        return out, idx, 1, list(shape), None
    try:
        arr = decode_episode(video, num_frames)
        if arr.shape[0] != num_frames or arr.dtype != np.uint8 or arr.ndim != 4:
            raise ValueError(f"decoded shape {arr.shape} dtype {arr.dtype}, expected ({num_frames}, H, W, 3) uint8")
        write_episode_atomic(out_path, arr)
        return out, idx, 0, [int(x) for x in arr.shape], None
    except Exception as error:  # noqa: BLE001 - collected and reported by the caller
        return out, idx, 2, None, f"{type(error).__name__}: {error}"


# ------------------------------------------------------------------------------------------------ status / check


def manifest_path(split_dir: Path) -> Path:
    return Path(split_dir) / "manifest.json"


def read_manifest(split_dir: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(manifest_path(split_dir).read_text())
    except (OSError, ValueError):
        return None


def split_status(cache_dir: str, data_path: str, split: str, n_needed: Optional[int], deep: bool = False) -> List[str]:
    """Problems (empty = usable) of the cache of one split for the first ``n_needed`` episodes (None = all).

    ``deep`` also compares the source videos' size / mtime with the manifest (``--check``)."""
    split_dir = Path(cache_dir) / split
    hint = f"(build: python -m lehami.frame_cache --config <config> --dataset pusht; dir {cache_dir})"
    man = read_manifest(split_dir)
    if man is None:
        return [f"frame cache split '{split}' has no manifest at {manifest_path(split_dir)} {hint}"]
    problems: List[str] = []
    if man.get("format") != FORMAT:
        problems.append(f"frame cache split '{split}': manifest format {man.get('format')} != {FORMAT}")
    if not man.get("complete"):
        problems.append(f"frame cache split '{split}' is incomplete (manifest complete=false) {hint}")
        return problems
    try:
        src_lengths = read_seq_lengths(Path(data_path), split)
    except (OSError, pickle.UnpicklingError) as error:
        return problems + [f"cannot read {Path(data_path) / split / 'seq_lengths.pkl'}: {error}"]
    n = len(src_lengths) if n_needed is None else min(int(n_needed), len(src_lengths))
    if man["n_episodes"] < n:
        problems.append(f"frame cache split '{split}' has {man['n_episodes']} episodes, {n} needed {hint}")
        return problems
    if [int(x) for x in man["seq_lengths"][:n]] != src_lengths[:n]:
        problems.append(f"frame cache split '{split}': seq_lengths differ from {data_path}/{split}/seq_lengths.pkl")
    missing = [i for i in range(n) if not ep_file(split_dir, i).is_file()]
    if missing:
        problems.append(f"frame cache split '{split}': {len(missing)} episode files missing, first {missing[:5]} {hint}")
    if deep:
        stale = []
        for i in range(n):
            try:
                st = os.stat(source_video(Path(data_path), split, i))
            except OSError:
                stale.append(i)
                continue
            if st.st_size != man["source"]["size"][i] or st.st_mtime_ns != man["source"]["mtime_ns"][i]:
                stale.append(i)
        if stale:
            problems.append(
                f"frame cache split '{split}': {len(stale)} source videos changed or missing since the build, "
                f"first {stale[:5]}"
            )
    return problems


def status(spec: Dict[str, Any], splits: Sequence[str], deep: bool = False) -> List[str]:
    """Problems of the configured cache for the thread0 loader keys ``splits`` (``train`` / ``valid``)."""
    from .benchmarks import expand_env

    fc = settings(spec)
    if fc is None:
        return []
    kwargs = expand_env(spec.get("loader_kwargs", {}))
    data_path, n_rollout = kwargs["data_path"], kwargs.get("n_rollout")
    out: List[str] = []
    for key in splits:
        out += split_status(fc["dir"], data_path, SPLIT_OF[key], n_rollout, deep=deep)
    return out


# ------------------------------------------------------------------------------------------------ reading


class EpisodeCache:
    """Read access to one split directory. Holds no arrays and no file handles: every read opens the episode file,
    preads the header and the offsets plus the compressed bytes of the requested frames, and decompresses them."""

    def __init__(self, split_dir: str):
        self.split_dir = Path(split_dir)

    def read_np(self, idx: int, frames: Sequence[int]) -> np.ndarray:
        """uint8 ``(len(frames), H, W, C)`` (a writable copy) of the given frames; IndexError outside ``0..T-1``."""
        path = ep_file(self.split_dir, idx)
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"frame cache episode file missing: {path} (build or complete the cache; there is no fallback)"
            ) from error
        try:
            (t, h, w, c), offsets = read_header(fd)
            base = HEADER_BYTES + (t + 1) * 8
            out = np.empty((len(frames), h, w, c), dtype=np.uint8)
            for n, f in enumerate(frames):
                f = int(f)
                if not 0 <= f < t:
                    raise IndexError(f"frame {f} out of range for episode {idx} with {t} frames")
                blob = os.pread(fd, int(offsets[f + 1] - offsets[f]), base + int(offsets[f]))
                out[n] = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(h, w, c)
            return out
        finally:
            os.close(fd)

    def num_frames(self, idx: int) -> int:
        fd = os.open(ep_file(self.split_dir, idx), os.O_RDONLY)
        try:
            return read_header(fd)[0][0]
        finally:
            os.close(fd)

    def read(self, idx: int, frames: Sequence[int]):
        """uint8 torch tensor ``(len(frames), H, W, 3)`` of the given frames."""
        import torch

        return torch.from_numpy(self.read_np(idx, list(frames)))


# registry used by the class-level get_frames replacement: resolved thread0 split data_path -> EpisodeCache
_REGISTRY: Dict[str, EpisodeCache] = {}
_ORIGINAL_GET_FRAMES = None
_WARNED: set = set()


def _image_from_cache(dset, idx: int, frames, cache: EpisodeCache):
    image = cache.read(int(idx), list(frames))  # THWC uint8
    image = image / 255.0
    image = image.permute(0, 3, 1, 2)  # == einops rearrange "T H W C -> T C H W" (a permuted view)
    if dset.transform:
        image = dset.transform(image)
    return image


def cached_get_frames(self, idx, frames):
    """``PushTDataset.get_frames`` with the frames from the cache of this dataset's split (original otherwise)."""
    cache = _REGISTRY.get(str(Path(self.data_path).resolve()))
    if cache is None:
        key = str(self.data_path)
        if key not in _WARNED:
            _WARNED.add(key)
            log(f"WARNING: no frame cache registered for {key}; decoding videos with decord")
        return _ORIGINAL_GET_FRAMES(self, idx, frames)
    frames = list(frames)
    act = self.actions[idx, frames]
    state = self.states[idx, frames]
    proprio = self.proprios[idx, frames]
    shape = self.shapes[idx]
    image = _image_from_cache(self, idx, frames, cache)
    obs = {"visual": image, "proprio": proprio}
    return obs, act, state, {"shape": shape}


def register(data_path: str, cache_dir: str, split: str) -> EpisodeCache:
    cache = EpisodeCache(str(Path(cache_dir) / split))
    _REGISTRY[str((Path(data_path) / split).resolve())] = cache
    return cache


def install_class_patch() -> None:
    """Replaces ``PushTDataset.get_frames`` (thread0 must be importable). Idempotent."""
    global _ORIGINAL_GET_FRAMES
    from datasets.pusht_dset import PushTDataset

    if PushTDataset.get_frames is cached_get_frames:
        return
    _ORIGINAL_GET_FRAMES = PushTDataset.get_frames
    PushTDataset.get_frames = cached_get_frames


def uninstall_class_patch() -> None:
    global _ORIGINAL_GET_FRAMES
    from datasets.pusht_dset import PushTDataset

    if PushTDataset.get_frames is cached_get_frames and _ORIGINAL_GET_FRAMES is not None:
        PushTDataset.get_frames = _ORIGINAL_GET_FRAMES
        _ORIGINAL_GET_FRAMES = None
    _REGISTRY.clear()


class CachedSlices:
    """Cache-backed ``TrajSlicerDataset``: same slices, same order, same items; decodes nothing.

    Only the frames the slice keeps are read and transformed (thread0 transforms the whole episode and then slices;
    the transform is per frame, so the result is the same; ``--verify`` / the selftest check bit equality)."""

    def __init__(self, inner, cache: EpisodeCache):
        self.inner = inner
        self.cache = cache

    def __getattr__(self, name):  # only called when normal lookup fails: forward to the wrapped slicer
        if name in ("inner", "cache") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        from einops import rearrange

        inner = self.inner
        i, start, end = inner.slices[idx]
        i, start, end = int(i), int(start), int(end)
        d = inner.dataset
        length = d.get_seq_length(i)
        frames = list(range(length)[start : end : inner.frameskip])
        everything = list(range(length))
        act = d.actions[i, everything][start:end]
        state = d.states[i, everything][frames]
        proprio = d.proprios[i, everything][frames]
        image = _image_from_cache(d, i, frames, self.cache)
        act = rearrange(act, "(n f) d -> n (f d)", n=inner.num_frames)
        return {"visual": image, "proprio": proprio}, act, state


def attach(slices: Dict[str, Any], trajectories: Dict[str, Any], spec: Dict[str, Any], need: Sequence[str]):
    """Applies the configured cache to the thread0 ``(slices, trajectories)`` for the loader keys in ``need``.

    Raises when the cache is required and not usable; with ``required: false`` it warns and leaves the data as is.
    Returns ``(slices, trajectories, active)``."""
    from .benchmarks import expand_env

    fc = settings(spec)
    if fc is None or not need:
        return slices, trajectories, False
    problems = status(spec, need)
    if problems:
        text = "; ".join(problems)
        if fc["required"]:
            raise RuntimeError(f"frame cache is required but not usable: {text}")
        log(f"WARNING frame cache not used (required: false): {text}")
        return slices, trajectories, False
    data_path = expand_env(spec["loader_kwargs"]["data_path"])
    install_class_patch()
    slices = dict(slices)
    for key in need:
        cache = register(data_path, fc["dir"], SPLIT_OF[key])
        slices[key] = CachedSlices(slices[key], cache)
    log(f"frame cache active: {fc['dir']} splits {[SPLIT_OF[k] for k in need]}")
    return slices, trajectories, True


def activate(spec: Dict[str, Any], need: Sequence[str] = ("valid",)) -> bool:
    """For code that builds its own thread0 dataset (the baseline's ``plan.planning_main``): registers the cache of
    the configured data path and patches ``get_frames``. Datasets with another ``data_path`` stay on decord
    (logged once). Raises when required and not usable."""
    from .benchmarks import expand_env

    fc = settings(spec)
    if fc is None:
        return False
    problems = status(spec, need)
    if problems:
        if fc["required"]:
            raise RuntimeError(f"frame cache is required but not usable: {'; '.join(problems)}")
        log(f"WARNING frame cache not used (required: false): {'; '.join(problems)}")
        return False
    install_class_patch()
    for key in need:
        register(expand_env(spec["loader_kwargs"]["data_path"]), fc["dir"], SPLIT_OF[key])
    return True


# ------------------------------------------------------------------------------------------------ build


def probe_frame_shape(data_path: Path, split: str, lengths: List[int], seed: int, n_probe: int = 10):
    """H, W of the first, last and a few random episodes (decord). Returns ``(H, W, notes)``; the maximum if they differ."""
    rng = random.Random(seed)
    picks = sorted({0, len(lengths) - 1, *[rng.randrange(len(lengths)) for _ in range(n_probe)]})
    sizes, notes = set(), []
    for i in picks:
        nfile, h, w, c = frame_size(str(source_video(data_path, split, i)))
        sizes.add((h, w, c))
        if nfile < lengths[i]:
            notes.append(f"episode {i}: video has {nfile} frames < seq_length {lengths[i]} (decoding it will fail)")
        elif nfile != lengths[i]:
            notes.append(f"episode {i}: video has {nfile} frames, seq_length {lengths[i]} (the first {lengths[i]} are cached)")
    if len(sizes) > 1:
        notes.append(f"frame sizes differ between probed episodes: {sorted(sizes)}; projection uses the largest")
    h = max(s[0] for s in sizes)
    w = max(s[1] for s in sizes)
    c = max(s[2] for s in sizes)
    return h, w, c, notes


def projection(data_path: Path, splits: Sequence[str], seed: int, n_sample: int = 20) -> Dict[str, Any]:
    """Estimated cache size (the compressed size is unknown before writing).

    Per split: ``T_i`` from ``seq_lengths.pkl``, ``H, W`` from ``probe_frame_shape``, and the compression ratio from a
    seeded sample of ``n_sample`` episodes that are decoded and packed in memory (nothing is written):
    ``estimate = sum(T_i) * (sample_compressed_bytes / sample_frames)``. ``raw_bytes = sum(T_i) * H * W * 3`` is reported
    for reference. The estimate is a mean over a sample, so the refusal in ``main`` applies a safety factor of 1.5."""
    out: Dict[str, Any] = {"splits": {}, "total_bytes": 0, "raw_bytes": 0}
    for split in splits:
        lengths = read_seq_lengths(data_path, split)
        h, w, c, notes = probe_frame_shape(data_path, split, lengths, seed)
        frames = int(sum(lengths))
        picks = random.Random(seed + 1).sample(range(len(lengths)), min(n_sample, len(lengths)))
        sample_bytes = sample_frames = 0
        for i in picks:
            arr = decode_episode(str(source_video(data_path, split, i)), lengths[i])
            sample_bytes += len(pack_episode(arr))
            sample_frames += int(arr.shape[0])
        per_frame = sample_bytes / max(sample_frames, 1)
        raw = frames * h * w * c
        size = int(frames * per_frame)
        out["splits"][split] = {
            "n_episodes": len(lengths), "total_frames": frames, "seq_length_min": min(lengths),
            "seq_length_mean": frames / len(lengths), "seq_length_max": max(lengths),
            "frame_shape": [h, w, c], "raw_bytes": raw, "projected_bytes": size,
            "sample_episodes": len(picks), "sample_frames": sample_frames,
            "sample_ratio": (sample_frames * h * w * c) / max(sample_bytes, 1), "notes": notes,
        }
        out["total_bytes"] += size
        out["raw_bytes"] += raw
    return out


def existing_bytes(cache_dir: Path, splits: Sequence[str]) -> int:
    total = 0
    for split in splits:
        d = Path(cache_dir) / split
        if d.is_dir():
            total += sum(p.stat().st_size for p in d.glob("ep_*.zfr"))
    return total


def gib(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def build_split(data_path: Path, cache_dir: Path, split: str, workers: int, min_free: int = 0) -> Dict[str, Any]:
    """Builds / resumes one split. Aborts cleanly (finished episodes kept, no manifest) when free disk < ``min_free``."""
    lengths = read_seq_lengths(data_path, split)
    split_dir = cache_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for stale in split_dir.glob("*.tmp.*"):  # leftovers of a killed build
        stale.unlink()
    man = manifest_path(split_dir)
    if man.exists():
        man.unlink()  # not complete until this build says so
    tasks = [(str(source_video(data_path, split, i)), str(ep_file(split_dir, i)), i, lengths[i]) for i in range(len(lengths))]
    shapes: Dict[int, List[int]] = {}
    errors: List[Tuple[int, str]] = []
    built = skipped = 0
    t0 = time.time()
    aborted = False
    batch = max(1, workers) * 16  # free disk is checked between batches; at most one batch is written after it drops
    done_total = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for lo in range(0, len(tasks), batch):
            if min_free and free_bytes(split_dir) < min_free:
                aborted = True
                log(f"{split}: ABORT, free disk {gib(free_bytes(split_dir))} < margin {gib(min_free)}; "
                    f"finished episodes are kept, run the same command again after freeing space")
                break
            for _, idx, state, shape, error in pool.map(_build_one, tasks[lo : lo + batch], chunksize=2):
                done_total += 1
                if state == 2:
                    errors.append((idx, error or ""))
                else:
                    shapes[idx] = shape or []
                    built += state == 0
                    skipped += state == 1
            if (lo // batch) % 10 == 0 or done_total == len(tasks):
                rate = done_total / max(time.time() - t0, 1e-9)
                log(f"{split}: {done_total}/{len(tasks)} episodes (built {built}, skipped {skipped}, errors {len(errors)}), "
                    f"{rate:.1f} ep/s, eta {(len(tasks) - done_total) / max(rate, 1e-9) / 60:.1f} min, "
                    f"free {gib(free_bytes(split_dir))}")
    result = {"split": split, "built": built, "skipped": skipped, "errors": errors, "complete": False, "aborted": aborted}
    if errors or aborted:
        return result
    stat = [os.stat(source_video(data_path, split, i)) for i in range(len(lengths))]
    uniq = sorted({tuple(s[1:]) for s in shapes.values()})
    nbytes = sum(ep_file(split_dir, i).stat().st_size for i in range(len(lengths)))
    manifest = {
        "format": FORMAT, "split": split, "complete": True, "n_episodes": len(lengths), "dtype": "uint8",
        "compression": COMPRESSION, "zlib_level": ZLIB_LEVEL,
        "layout": "ep_<idx:06d>.zfr: header(magic,T,H,W,C) + int64 offsets(T+1) + per-frame zlib payload; frame = raw uint8 (H, W, 3) of decord get_batch(range(T))",
        "frame_shapes": [list(s) for s in uniq], "total_frames": int(sum(lengths)), "total_bytes": int(nbytes),
        "compressed_bytes": int(nbytes),
        "raw_bytes": int(sum(l * s[1] * s[2] * s[3] for l, s in ((lengths[i], shapes[i]) for i in range(len(lengths))))),
        "seq_lengths": lengths, "source_dir": str(data_path / split / "obses"),
        "source": {"size": [s.st_size for s in stat], "mtime_ns": [s.st_mtime_ns for s in stat]},
        "built_unix": time.time(),
    }
    try:
        import decord

        manifest["decord_version"] = getattr(decord, "__version__", None)
    except ImportError:
        pass
    tmp = man.with_name(man.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, man)
    result.update(complete=True, total_bytes=int(nbytes), frame_shapes=manifest["frame_shapes"])
    return result


# ------------------------------------------------------------------------------------------------ verify


def verify_frames(data_path: Path, cache_dir: Path, splits: Sequence[str], k: int, seed: int) -> Tuple[int, int]:
    """``k`` seeded samples (split, episode, whole episode or random frame subset): cache vs decord, exactly."""
    rng = random.Random(seed)
    lengths = {s: read_seq_lengths(data_path, s) for s in splits}
    bad = 0
    for n in range(k):
        split = rng.choice(list(splits))
        idx = rng.randrange(len(lengths[split]))
        length = lengths[split][idx]
        if n % 2 == 0:
            frames = list(range(length))
        else:
            frames = sorted(rng.sample(range(length), min(length, rng.randint(1, 8))))
        ref = decode_frames(str(source_video(data_path, split, idx)), frames)
        got = np.asarray(EpisodeCache(str(cache_dir / split)).read_np(idx, frames))
        same = ref.shape == got.shape and ref.dtype == got.dtype and bool(np.array_equal(ref, got))
        if not same:
            bad += 1
            log(f"MISMATCH split {split} episode {idx} frames {frames[:6]}...: ref {ref.shape} {ref.dtype}, cache {got.shape} {got.dtype}")
    log(f"verify frames: {k} samples, {bad} mismatches")
    return k, bad


def verify_items(spec: Dict[str, Any], thread0_dir: str, seed: int, seq_len: int, m: int) -> Tuple[int, int]:
    """``m`` seeded slices per split: ``CachedSlices[i]`` and the class-patched ``TrajSlicerDataset[i]`` against the
    unpatched thread0 item (decord), compared with ``torch.equal`` on every tensor."""
    import importlib

    import torch
    from .benchmarks import expand_env, use_thread0
    from .train import set_seed

    use_thread0(Path(thread0_dir))
    from datasets.img_transforms import default_transform

    fc = settings(spec)
    module, _, attr = spec["loader"].rpartition(".")
    loader = getattr(importlib.import_module(module), attr)
    set_seed(seed)
    slices, trajectories = loader(
        transform=default_transform(spec.get("image_size", 224)), num_hist=seq_len, num_pred=0,
        frameskip=spec["frameskip"], **expand_env(spec.get("loader_kwargs", {})),
    )
    rng = random.Random(seed)
    picks = {key: [rng.randrange(len(slices[key])) for _ in range(m)] for key in ("train", "valid")}
    reference = {key: [slices[key][j] for j in picks[key]] for key in picks}  # unpatched: decord
    reference_full = {key: [trajectories[key][i] for i in (0, len(trajectories[key]) - 1)] for key in picks}
    data_path = expand_env(spec["loader_kwargs"]["data_path"])
    for key in picks:
        register(data_path, fc["dir"], SPLIT_OF[key])
    install_class_patch()
    bad = total = 0

    def same(a, b) -> bool:
        return all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))

    def flat(item):
        return [item[0]["visual"], item[0]["proprio"], item[1], item[2]]

    try:
        for key in picks:
            wrapped = CachedSlices(slices[key], register(data_path, fc["dir"], SPLIT_OF[key]))
            for pos, j in enumerate(picks[key]):
                for name, got in (("CachedSlices", wrapped[j]), ("patched get_frames", slices[key][j])):
                    total += 1
                    if not same(flat(reference[key][pos]), flat(got)):
                        bad += 1
                        log(f"ITEM MISMATCH {name} split {key} slice {j}")
            for pos, i in enumerate((0, len(trajectories[key]) - 1)):
                total += 1
                got = trajectories[key][i]
                if not same(flat(reference_full[key][pos]), flat(got)):
                    bad += 1
                    log(f"ITEM MISMATCH full episode split {key} episode {i}")
    finally:
        uninstall_class_patch()
    log(f"verify items: {total} comparisons, {bad} mismatches")
    return total, bad


# ------------------------------------------------------------------------------------------------ cli


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", default="pusht")
    p.add_argument("--smoke", action="store_true", help="read the config with its smoke overrides applied")
    p.add_argument("--workers", type=int, default=None, help="default: min(cgroup CPU quota, 8); a training run may share the quota")
    p.add_argument("--sample", type=int, default=20, help="episodes per split compressed in memory to estimate the size")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--dir", default=None, help="override frame_cache.dir of the config")
    p.add_argument("--margin-gb", type=float, default=20.0, help="free disk to leave untouched (GiB)")
    p.add_argument("--dry-run", action="store_true", help="print the projection and stop")
    p.add_argument("--verify", type=int, default=None, metavar="K", help="compare K seeded samples with decord and stop")
    p.add_argument("--verify-items", type=int, default=8, help="with --verify: dataset items per split (0 = skip)")
    p.add_argument("--seq-len", type=int, default=None, help="with --verify: frames per slice (default history + horizon)")
    p.add_argument("--seed", type=int, default=0, help="seed of the probe / verify sampling")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from .benchmarks import expand_env
    from .experiment import load_config

    cfg, _ = load_config(args.config, args.smoke)
    spec = dict(cfg["datasets"][args.dataset])
    if args.dir:
        spec["frame_cache"] = {"dir": args.dir, "required": True}
    if not spec.get("frame_cache"):
        log(f"datasets.{args.dataset} has no frame_cache section (and no --dir)")
        return 2
    fc = settings(spec)
    data_path = Path(expand_env(spec["loader_kwargs"]["data_path"]))
    cache_dir = Path(fc["dir"])
    log(f"data {data_path} -> cache {cache_dir}; splits {args.splits}")

    if args.verify is not None:
        todo = [s for s in args.splits if split_status(str(cache_dir), str(data_path), s, None)]
        if todo:
            log(f"PROBLEM cache not complete for splits {todo}: {split_status(str(cache_dir), str(data_path), todo[0], None)}")
            return 2
        _, bad = verify_frames(data_path, cache_dir, args.splits, args.verify, args.seed)
        if args.verify_items > 0 and spec.get("type") == "thread0":
            hist = (cfg.get("model") or {}).get("history", 2) + (cfg.get("train") or {}).get("rollout_horizon", 4)
            _, bad_items = verify_items(spec, cfg["thread0_dir"], args.seed, args.seq_len or hist, args.verify_items)
            bad += bad_items
        log("VERIFY " + ("FAILED" if bad else "PASSED (exact equality)"))
        return 1 if bad else 0

    proj = projection(data_path, args.splits, args.seed, args.sample)
    for split, info in proj["splits"].items():
        log(f"projection {split}: {info['n_episodes']} episodes, {info['total_frames']} frames "
            f"(T min/mean/max {info['seq_length_min']}/{info['seq_length_mean']:.1f}/{info['seq_length_max']}), "
            f"frame {info['frame_shape']} uint8, raw {gib(info['raw_bytes'])}; sample {info['sample_episodes']} episodes "
            f"ratio {info['sample_ratio']:.1f}x -> estimated {gib(info['projected_bytes'])}")
        for note in info["notes"]:
            log(f"  note: {note}")
    have = existing_bytes(cache_dir, args.splits)
    remaining = max(0, proj["total_bytes"] - have)
    free = free_bytes(cache_dir)
    margin = int(args.margin_gb * 2**30)
    log(f"estimated total {gib(proj['total_bytes'])} (raw {gib(proj['raw_bytes'])}) = sum(T_i) * sample compressed bytes/frame "
        f"(zlib level {ZLIB_LEVEL} per frame); already written {gib(have)}; still to write {gib(remaining)}; "
        f"free {gib(free)}; margin {gib(margin)}; safety factor {SAFETY}")
    if remaining * SAFETY > free - margin:
        log(f"REFUSED: still to write {gib(remaining)} x {SAFETY} > free {gib(free)} - margin {gib(margin)}. Nothing was written.")
        return 3
    if args.dry_run:
        log("dry run: nothing written")
        return 0

    workers = args.workers or min(cpu_quota(), 8)
    log(f"decoding with {workers} worker processes (cgroup/affinity quota {cpu_quota()})")
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for split in args.splits:
        res = build_split(data_path, cache_dir, split, workers, margin)
        if res["complete"]:
            log(f"{split}: complete, built {res['built']}, skipped {res['skipped']}, {gib(res['total_bytes'])}, "
                f"shapes {res['frame_shapes']}")
        else:
            failed = True
            log(f"{split}: INCOMPLETE, {len(res['errors'])} errors, first {res['errors'][:3]}")
            if res.get("aborted"):
                return 4
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
