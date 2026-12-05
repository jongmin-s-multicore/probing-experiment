"""Training data of 023: train-part split, slices (t, t+frameskip) as LazyTrajSlicerDataset, per-epoch order, frozen-token cache (fp16 memmap) reader.
Pure numpy except the TrainCache.batch torch conversion."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import read_json, write_json


# ------------------------------------------------------------------------------------------------ split / slices (replicates the branch loader)
def split_indices(n, frac=0.9, seed=42):
    """Same as datasets.traj_dset.split_traj_datasets -> random_split_traj: lengths [int(frac*n), n-int(frac*n)], randperm(generator seed). Returns (train_idx, val_idx) lists."""
    import torch
    lengths = [int(frac * n), n - int(frac * n)]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed))).tolist()
    return perm[:lengths[0]], perm[lengths[0]:]


def enumerate_slices(seq_lengths, num_frames=2, frameskip=5):
    """(row, start, end) for every window like TrajSlicerDataset: start in range(T - num_frames*frameskip + 1), end = start + num_frames*frameskip, rows in the given order.
    Episodes with T - num_frames < 0 are ignored (as the branch). Returns int64 array (N,3) in construction order (not permuted)."""
    out = []
    for r, T in enumerate(seq_lengths):
        T = int(T)
        if T - num_frames < 0:
            continue
        for s in range(T - num_frames * frameskip + 1):
            out.append((r, s, s + num_frames * frameskip))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def epoch_order(n, seed, epoch, order_seed_base=0):
    """Order of the slices in epoch e of finetune seed s: independent of the arm."""
    return np.random.RandomState(int(order_seed_base) + 1000 * int(seed) + int(epoch)).permutation(n)


def steps_per_epoch(n, batch):
    return (int(n) + int(batch) - 1) // int(batch)


_SLICE_ORDER_CACHE = {}


def batch_slice_ids(step, n, batch, spe, seed, order_seed_base=0, _cache=None):
    """slice ids (into enumerate_slices output) of optimizer step `step` (0-based). Last batch of an epoch is partial (DataLoader drop_last False)."""
    cache = _SLICE_ORDER_CACHE if _cache is None else _cache
    ep, j = divmod(int(step), int(spe))
    key = (int(n), int(seed), ep, int(order_seed_base))
    if key not in cache:
        cache.clear()
        cache[key] = epoch_order(n, seed, ep, order_seed_base)
    return cache[key][j * batch:(j + 1) * batch]


# ------------------------------------------------------------------------------------------------ manifest
def build_manifest(cfg, cfg2, listing, data_root, episodes_per_level):
    from exp018 import data as D18
    man = D18.build_manifest(cfg, cfg2, listing, data_root, episodes_per_level)
    man["name"] = "exp023_%s_%dper" % ("+".join(cfg["data"]["train_levels"]), int(episodes_per_level))
    return man


# ------------------------------------------------------------------------------------------------ train cache
def train_cache_dir(paths, smoke):
    return Path(paths["cache"]) / ("train_smoke" if smoke else "train_main")


def eval_cache_dir(paths, smoke):
    return Path(paths["cache"]) / ("eval_smoke" if smoke else "eval_main")


class TrainCache:
    """Reads the fp16 token memmap of the train-part episodes. Row r = r-th train-part episode in `episodes.json` order (= the order of the split train indices)."""

    def __init__(self, cdir, frameskip=5, num_frames=2):
        cdir = Path(cdir)
        if not (cdir / "DONE").exists():
            raise FileNotFoundError("%s/DONE missing - run: python run.py cache --kind train" % cdir)
        self.dir = cdir
        self.tokens = np.load(cdir / "tokens.npy", mmap_mode="r")
        self.n_obs = np.load(cdir / "n_obs.npy")
        self.n_act = np.load(cdir / "n_act.npy")
        self.actions_raw = np.load(cdir / "actions_raw.npy")
        st = np.load(cdir / "action_stats.npz")
        self.a_mean, self.a_std = st["mean"].astype(np.float32), st["std"].astype(np.float32)
        self.cov0 = np.load(cdir / "cov0.npy")
        self.episodes = read_json(cdir / "episodes.json")
        self.meta = read_json(cdir / "meta.json")
        self.frameskip, self.num_frames = frameskip, num_frames
        self.slices = enumerate_slices(self.n_act, num_frames, frameskip)
        assert (self.slices[:, 1] + frameskip < self.n_obs[self.slices[:, 0]]).all(), "slice reaches beyond the cached frames"

    def __len__(self):
        return len(self.slices)

    def batch(self, ids):
        """-> dict of numpy arrays: vis (B,2,196,384) float32, vis0 (B,196,384), acts (B,2,30) normalized/grouped, cov (B,196), rows (B,)."""
        fs, nf = self.frameskip, self.num_frames
        sl = self.slices[np.asarray(ids)]
        vis = np.stack([np.asarray(self.tokens[r, s:e:fs], dtype=np.float32) for r, s, e in sl])
        vis0 = np.stack([np.asarray(self.tokens[r, 0], dtype=np.float32) for r, _, _ in sl])
        acts = []
        for r, s, e in sl:
            a = (self.actions_raw[r, s:e] - self.a_mean) / self.a_std
            acts.append(a.reshape(nf, -1))
        return {"vis": vis, "vis0": vis0, "acts": np.stack(acts).astype(np.float32), "cov": self.cov0[sl[:, 0]], "rows": sl[:, 0]}


def raw_action_pad(actions_list):
    """list of (T_i,A) float arrays -> (N, Tmax, A) zero padded, n (N,)"""
    n = np.array([len(a) for a in actions_list])
    out = np.zeros((len(actions_list), int(n.max()), actions_list[0].shape[1]), np.float32)
    for i, a in enumerate(actions_list):
        out[i, :len(a)] = np.asarray(a)
    return out, n


def action_stats(actions_list):
    """mean and unbiased std + 1e-6 over all frames of all episodes (as ManifestDataset)."""
    import torch
    allact = torch.cat([torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in actions_list])
    return allact.mean(0).numpy(), (allact.std(0) + 1e-6).numpy()
