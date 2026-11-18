"""Cache layout, row table, pooled representations, meta bundle for experiment 016 (numpy only; no torch).

Row layout (verified in `check` against 010 tasks_ts2000.npz row/lvl/s_eval and 014's description): cache rows 0..899 = train part (a060, ind, a160 x 300), rows 900..1799 = test part
(levels in 002 config order a026 ... a248, 100 each): test row = 900 + 100 * level_index + rank.  Frame axis of the 4 local caches: [0,1,2,3,8,9,10,11].

Representation names
  enc_dino / enc_rand            : $EXP004_CACHE/enc/tokens_k12.npy / rand_k12.npy                (frozen DINOv2, trained / random-init)
  pred_b_s<k> / pred_rand_s<k>   : k = 0: $EXP005_CACHE/feat_pred_out6.npy / feat_pred_out6_rand.npy;  k >= 1: $EXP016_CACHE/feat_pred_out6[_rand]_s<k>.npy (written by `extract`)
  pixel16                        : $EXP016_CACHE/meta/pixel16.npy (E,8,16,16,3) -> 768 columns per frame (written by `export_meta`)
  actions                        : $EXP016_CACHE/meta/actions_raw.npy (E,60,6) -> frame f: actions_raw[5f:5f+5] flattened (30 columns)
Pooled files `$EXP016_CACHE/pooled/<name>.npy` (E,8,384) float32 = mean over the 196 patch tokens are created on first use (and by `extract`); a pooled file alone is enough."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import base as B

CHUNK = 60


def build_rows(cfg, cfg2):
    levels = list(cfg2["data"]["levels"])
    roles = {}
    for r, ls in cfg2["data"]["roles"].items():
        for l in ls:
            roles[l] = r
    for l in cfg2["data"]["train_levels_b"]:
        roles[l] = "trained"
    rows = []
    for part, lv, n in (("train", cfg2["data"]["train_levels_b"], cfg2["data"]["train_episodes_per_level"]), ("test", levels, cfg2["data"]["eval_episodes_per_level"])):
        for l in lv:
            for i in range(n):
                rows.append({"id": len(rows), "part": part, "level": l, "role": roles[l], "rank_in_level": i, "nominal_log_area": B.area_ratio_s(cfg2, l)})
    return rows


def row_arrays(rows, levels):
    """level index (E,), s (E,), role (E,) str, part (E,) str."""
    lv = np.array([levels.index(r["level"]) for r in rows])
    s = np.array([r["nominal_log_area"] for r in rows], np.float64)
    role = np.array([r["role"] for r in rows])
    part = np.array([r["part"] for r in rows])
    return lv, s, role, part


def meta_dir(paths):
    return paths["cache016"] / "meta"


def pooled_dir(paths):
    return paths["cache016"] / "pooled"


def rep_sources(cfg, paths):
    """{name: {"full": Path|None, "pooled": Path}} for all encoder / predictor representations named in the config."""
    c4, c5, c16 = paths["cache004"], paths["cache005"], paths["cache016"]
    pd = pooled_dir(paths)
    src = {"enc_dino": {"full": c4 / "enc" / "tokens_k12.npy"}, "enc_rand": {"full": c4 / "enc" / "rand_k12.npy"}}
    for k in cfg["representations"]["train_seeds"]:
        k = int(k)
        src["pred_b_s%d" % k] = {"full": (c5 / "feat_pred_out6.npy") if k == 0 else (c16 / ("feat_pred_out6_s%d.npy" % k))}
        src["pred_rand_s%d" % k] = {"full": (c5 / "feat_pred_out6_rand.npy") if k == 0 else (c16 / ("feat_pred_out6_rand_s%d.npy" % k))}
    for n, d in src.items():
        d["pooled"] = pd / (n + ".npy")
    return src


def rep_available(d):
    return d["pooled"].exists() or d["full"].exists()


def pool_full(full_path, out_path, expect_shape=None, log=None):
    """Patch mean (float32 accumulation) of a (E,nF,196,384) float16 memmap, written to out_path as float32 (E,nF,384). Chunked; memory-mapped read."""
    a = np.load(full_path, mmap_mode="r")
    if a.ndim != 4:
        raise ValueError("%s: expected 4 dims (E,nF,P,d), got %s" % (full_path, a.shape))
    if expect_shape is not None and tuple(a.shape[:2]) != tuple(expect_shape):
        raise ValueError("%s: shape %s, expected leading dims %s" % (full_path, a.shape, expect_shape))
    out = np.empty((a.shape[0], a.shape[1], a.shape[3]), np.float32)
    for i in range(0, a.shape[0], CHUNK):
        out[i:i + CHUNK] = np.asarray(a[i:i + CHUNK], dtype=np.float32).mean(2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, out_path)
    if log:
        log("pooled %s -> %s %s" % (full_path, out_path, out.shape))
    return out


def load_pooled(d, expect_shape=None, log=None):
    if d["pooled"].exists():
        return np.load(d["pooled"])
    if d["full"].exists():
        return pool_full(d["full"], d["pooled"], expect_shape, log)
    raise FileNotFoundError("neither %s nor %s exists" % (d["pooled"], d["full"]))


def load_meta(paths, cfg, nF=8):
    """Returns dict: mask_raw (E,8,3) or None, actions (E,8,30) or None, pixel16 (E,8,768) or None, rows (list) or None, meta (dict) or None, missing (list of str)."""
    md = meta_dir(paths)
    out = {"mask_raw": None, "actions": None, "pixel16": None, "rows": None, "meta": None, "missing": []}
    frames = list(cfg["data"]["cached_frames"])
    p = md / "mask_feat.npy"
    if p.exists():
        m = np.load(p)
        out["mask_raw"] = m[:, frames].astype(np.float64) if m.shape[1] == 13 else m.astype(np.float64)
    else:
        out["missing"].append(str(p))
    p = md / "actions_raw.npy"
    if p.exists():
        a = np.load(p)
        ch = int(cfg["representations"]["action_chunk"])
        out["actions"] = np.stack([a[:, ch * f: ch * f + ch].reshape(a.shape[0], -1) for f in frames], 1).astype(np.float64)
    else:
        out["missing"].append(str(p))
    p = md / "pixel16.npy"
    if p.exists():
        px = np.load(p)
        out["pixel16"] = px.reshape(px.shape[0], px.shape[1], -1).astype(np.float64)
    else:
        out["missing"].append(str(p))
    if (md / "rows.json").exists():
        out["rows"] = B.read_json(md / "rows.json")
    if (md / "meta.json").exists():
        out["meta"] = B.read_json(md / "meta.json")
    return out


def export_meta_arrays(C, cfg, grid=16, log=None, chunk=50):
    """From a 002 Q1 cache dict (memmaps frames_u8 (E,13,224,224,3), mask_feat (E,13,3), actions_raw (E,60,6), rows list) -> arrays for the meta bundle.
    pixel16 = block mean of the cached frames at cfg data.cached_frames (grid x grid blocks, values in [0,1], float16)."""
    frames = list(cfg["data"]["cached_frames"])
    E = int(C["mask_feat"].shape[0])
    px = np.empty((E, len(frames), grid, grid, 3), np.float16)
    for i in range(0, E, chunk):
        u8 = np.asarray(C["frames_u8"][i:i + chunk][:, frames], dtype=np.float32) / 255.0      # (b,nF,224,224,3)
        b, nf, H, W, _ = u8.shape
        if H % grid or W % grid:
            raise ValueError("frame size %dx%d is not divisible by grid %d" % (H, W, grid))
        px[i:i + chunk] = u8.reshape(b, nf, grid, H // grid, grid, W // grid, 3).mean((3, 5)).astype(np.float16)
        if log:
            log("pixel16 %d/%d" % (min(E, i + chunk), E))
    return {"mask_feat": np.asarray(C["mask_feat"], np.float32), "actions_raw": np.asarray(C["actions_raw"], np.float32), "pixel16": px}
