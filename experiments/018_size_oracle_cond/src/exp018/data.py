"""Training data for the N and O arms. The 002 ManifestDataset (branch ACWMPhysDataset subclass) is used UNMODIFIED as base; a subclass only changes
`get_frames`: obs["proprio"] = c (O arm) instead of the zero vector (N arm). Model code is not touched (design doc S3: proprio slot, F14).
hydra target for train.py:  exp018.data.load_manifest_slice_train_val  (+env.dataset.manifest=..., +env.dataset.cond_file=...). Needs src/ of 018 and 002 on PYTHONPATH."""
from __future__ import annotations

from pathlib import Path

from .base import read_json, write_json


# ------------------------------------------------------------------------------------------------ pure python
def build_manifest(cfg, cfg002, listing, data_root, episodes_per_level, levels=None, part="train"):
    """Same order and selection as exp002.data.build_train_manifest: first N episodes of each *_train split, level-grouped (a060, ind, a160)."""
    from exp002 import data as D2
    levels = list(levels or cfg["data"]["train_levels"])
    eps = []
    for lvl in levels:
        sp = D2.split_name(cfg002, lvl, part)
        for nm in D2.select_first(listing[sp], int(episodes_per_level)):
            eps.append({"dir": str(Path(data_root) / sp), "split": sp, "name": nm, "group": lvl})
    keys = [(e["split"], e["name"]) for e in eps]
    assert len(set(keys)) == len(keys), "duplicate episodes"
    gc = {}
    for e in eps:
        gc[e["group"]] = gc.get(e["group"], 0) + 1
    return {"name": "exp018_%s_%dper" % ("+".join(levels), int(episodes_per_level)), "n_episodes": len(eps), "group_counts": gc, "episodes": eps}


def cond_file_content(cfg, cfg002, arm):
    """JSON handed to the loader. N: every level -> 0 (== the 002 zero proprio). O: level -> c."""
    from .base import cond_table
    t = cond_table(cfg, cfg002)
    if arm == "O":
        vals = {l: t[l] for l in cfg["data"]["train_levels"]}
    elif arm == "N":
        vals = {l: 0.0 for l in cfg["data"]["train_levels"]}
    else:
        raise ValueError(arm)
    return {"arm": arm, "level_values": vals, "transform": cfg["cond"]["transform"], "scale": cfg["cond"]["scale"], "offset": cfg["cond"]["offset"]}


def episode_cond_values(episodes, cond):
    """list of per-episode c from episode['group'] (level)."""
    lv = cond["level_values"]
    miss = sorted({e["group"] for e in episodes if e.get("group") not in lv})
    if miss:
        raise KeyError("levels without a condition value: %s" % miss)
    return [float(lv[e["group"]]) for e in episodes]


# ------------------------------------------------------------------------------------------------ torch part
def make_cond_dataset_class(base_cls=None):
    """CondDataset(ManifestDataset): obs['proprio'] = c of the episode's level, repeated over the requested frames. base_cls is injectable for the CPU selftest."""
    import torch
    if base_cls is None:
        from exp002.data import make_dataset_class
        base_cls = make_dataset_class()

    class CondDataset(base_cls):
        def __init__(self, episodes, cond, **kw):
            super().__init__(episodes, **kw)
            self.cond_arm = cond["arm"]
            self.ep_cond = episode_cond_values(episodes, cond)

        def get_frames(self, idx, frames):
            obs, state = super().get_frames(idx, frames)
            n = len(list(frames))
            assert obs["proprio"].shape == (n, 1) and float(obs["proprio"].abs().sum()) == 0.0, "base proprio is expected to be the zero vector (F14)"
            obs["proprio"] = torch.full((n, 1), float(self.ep_cond[idx]), dtype=obs["proprio"].dtype)
            return obs, state

    return CondDataset


def load_manifest_slice_train_val(transform, data_path, manifest, cond_file, n_rollout=None, exclude=(), normalize_action=False, action_dims=None,
                                  action_format="raw", split_ratio=0.9, num_hist=0, num_pred=0, frameskip=0, val_split_seed=42):
    """Same as exp002.data.load_manifest_slice_train_val (0.9/0.1 episode split seed 42, LazyTrajSlicerDataset) but with the condition in the proprio slot."""
    from datasets.traj_dset import split_traj_datasets
    from datasets.acwm_pour_water_dset import LazyTrajSlicerDataset
    eps = read_json(manifest)["episodes"]
    if n_rollout:
        eps = eps[:n_rollout]
    cond = read_json(cond_file)
    ds = make_cond_dataset_class()(eps, cond, transform=transform, normalize_action=normalize_action, action_dims=action_dims, action_format=action_format)
    dset_train, dset_val = split_traj_datasets(ds, train_fraction=split_ratio, random_seed=val_split_seed)
    nf = num_hist + num_pred
    datasets = {"train": LazyTrajSlicerDataset(dset_train, nf, frameskip), "valid": LazyTrajSlicerDataset(dset_val, nf, frameskip)}
    return datasets, {"train": dset_train, "valid": dset_val}
