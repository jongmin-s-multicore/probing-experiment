"""Track store (CoTracker pseudo ground truth) and the anchor-augmented slice dataset. Pure numpy part is CPU-testable; the torch Dataset wrapper only needs the
branch LazyTrajSlicerDataset interface (.slices, .dataset (TrajSubset or dataset), items (obs, act, state))."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import anchor as A

FRAMES = 65


def key_of(split, name):
    return "%s/%s" % (split, name)


class TrackStore:
    """$EXP017_CACHE/tracks/: pos.npy (E,65,K,2) float32 normalized (x,y); vis.npy (E,65,K) float32; anchors0.npy (E,K,2) float64 (FPS on the frame-0 mask);
    area0.npy (E,) float32 mask px of frame 0 (224); keys.json (list 'split/name'); meta.json; DONE."""

    def __init__(self, root):
        r = Path(root)
        self.pos = np.load(r / "pos.npy", mmap_mode="r")
        self.vis = np.load(r / "vis.npy", mmap_mode="r")
        self.anchors0 = np.load(r / "anchors0.npy", mmap_mode="r")
        self.area0 = np.load(r / "area0.npy")
        self.keys = json.loads((r / "keys.json").read_text())
        self.index = {k: i for i, k in enumerate(self.keys)}

    def row(self, key):
        return self.index[key]


def make_anchor_fields(variant_spec, key, start, frameskip, cfg, tracks=None, row=None):
    """Per-sample numpy fields for the training batch (pure function). tracks: TrackStore-like with pos/vis/anchors0/area0 (None for M0/M1).
    Returns dict (float32/int64 arrays). Fields not used by a variant are still filled when possible so that every variant has the same batch structure."""
    ac = cfg["anchor"]
    K, ns = int(ac["K"]), int(ac["n_spring"])
    kind = variant_spec["anchor"]
    if kind is None:
        return {}
    if kind == "random":
        p0 = A.random_anchors(K, key, float(ac["rand_margin"]))
        pos_in = p0.copy()
        p_tgt = p0.copy()
        vis = np.ones(K)
        scale = 0.3
        edges = A.knn_edges(p0, ns)
        rest = A.rest_lengths(p0, edges)
        rest_s = A.scalar_rest(p0, ns)
    else:
        p0 = np.asarray(tracks.anchors0[row], np.float64)
        scale = A.cloth_size(float(tracks.area0[row]))
        edges = A.knn_edges(p0, ns)
        rest = A.rest_lengths(p0, edges)
        rest_s = A.scalar_rest(p0, ns)
        vis = np.asarray(tracks.vis[row, start], np.float32)
        p_tgt = np.asarray(tracks.pos[row, start + frameskip], np.float64)
        if variant_spec["pos_in"] == "tracked":
            pos_in = np.asarray(tracks.pos[row, start], np.float64)
        else:                       # static (M2-nosup) or per_frame (M3-remask: overwritten in the loop from the frame mask)
            pos_in = p0.copy()
            vis = np.ones(K, np.float32)
    f = lambda a, dt=np.float32: np.asarray(a, dt)
    return {"pos_in": f(pos_in), "p_tgt": f(p_tgt), "vis_in": f(vis), "p0": f(p0), "edges": f(edges, np.int64), "rest": f(rest), "rest_scalar": f([rest_s]),
            "scale": f([scale]), "sym": f([float(A.is_initial_flat(start + frameskip, int(ac["flat_max_raw_frame"])))])}


def build_dataset_class():
    import torch

    class AnchorSliceDataset(torch.utils.data.Dataset):
        """Wraps the branch LazyTrajSlicerDataset (same slices, same order as 002). Returns (obs, act, state, anc) with anc = make_anchor_fields."""

        def __init__(self, base, variant_spec, cfg, tracks=None, frameskip=5):
            self.base, self.spec, self.cfg, self.tracks, self.fs = base, variant_spec, cfg, tracks, frameskip
            self.n_sources = None

        def __len__(self):
            return len(self.base)

        def _episode(self, idx):
            i, start, end = (int(x) for x in self.base.slices[idx])
            d = self.base.dataset
            if hasattr(d, "indices"):
                inner, j = d.dataset, int(d.indices[i])
            else:
                inner, j = d, i
            return inner.ep_dirs[j].name, inner.video_names[j], start

        def __getitem__(self, idx):
            obs, act, state = self.base[idx]
            split, name, start = self._episode(idx)
            key = key_of(split, name)
            row = self.tracks.row(key) if self.tracks is not None else None
            anc = make_anchor_fields(self.spec, key, start, self.fs, self.cfg, self.tracks, row)
            anc["start"] = np.asarray([start], np.int64)
            return obs, act, state, {k: torch.as_tensor(v) for k, v in anc.items()}

    return AnchorSliceDataset
