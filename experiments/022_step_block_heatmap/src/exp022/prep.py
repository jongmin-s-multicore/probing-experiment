"""Torch-free preparation: smoke mini cache from the (mounted, read only) 002 cache, and the patch-mean of the cached encoder tokens (the same pooled_tokens as 006 stage `pool`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import base as B
from .base import log


def select_rows(rows, eval_rank, train_rank, train_levels):
    """Cache row indices (original order kept: train rows first): test rows with rank_in_level < eval_rank (all levels), train rows of the probe-training levels with rank_in_level < train_rank."""
    sel = []
    for i, r in enumerate(rows):
        if r["part"] == "test" and int(r["rank_in_level"]) < eval_rank:
            sel.append(i)
        elif r["part"] == "train" and r["level"] in train_levels and int(r["rank_in_level"]) < train_rank:
            sel.append(i)
    return sel


def build_mini(cfg, out_dir, remote):
    """Writes <out_dir>/{frames_u8,tokens_dino,actions_raw}.npy, episodes.json, meta.json, DONE with the selected rows. Source files are opened read only (memmap) and never copied whole."""
    remote, out = Path(remote), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = B.read_json(remote / "episodes.json")
    sm = cfg["impl"]["smoke"]
    sel = select_rows(rows, int(sm["eval_rank_per_level"]), int(sm["train_rank_per_level"]), list(cfg["probe_train_levels"]))
    assert all(rows[i]["part"] == "train" for i in sel[:sum(1 for i in sel if rows[i]["part"] == "train")]), "train rows must come first"
    new_rows = []
    for j, i in enumerate(sel):
        r = dict(rows[i])
        r["orig_id"], r["id"] = rows[i].get("id", i), j
        new_rows.append(r)
    B.write_json(new_rows, out / "episodes.json")
    for name in ("frames_u8", "tokens_dino", "actions_raw"):
        src = np.load(remote / (name + ".npy"), mmap_mode="r")
        arr = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=src.dtype, shape=(len(sel),) + tuple(src.shape[1:]))
        for a in range(0, len(sel), 16):
            idx = sel[a:a + 16]
            arr[a:a + len(idx)] = np.stack([np.asarray(src[i]) for i in idx])
        arr.flush()
        log("mini %s: %d rows" % (name, len(sel)))
    meta = B.read_json(remote / "meta.json")
    meta["mini"] = {"selected_orig_rows": sel, "source": str(remote)}
    B.write_json(meta, out / "meta.json")
    (out / "DONE").write_text("ok\n")
    return sel


def pool_tokens(data_dir, out_path, chunk=32):
    """(E,13,196,384) cached encoder tokens -> (E,13,384) float32 patch means (exp002 probes.pool, chunked), as 006 stage_pool."""
    from exp002 import probes as PR
    tok = np.load(Path(data_dir) / "tokens_dino.npy", mmap_mode="r")
    out = np.zeros((tok.shape[0], tok.shape[1], tok.shape[3]), np.float32)
    for s in range(0, tok.shape[0], chunk):
        out[s:s + chunk] = PR.pool(tok[s:s + chunk])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, out)
    log("pooled tokens %s -> %s" % (out.shape, out_path))
    return out.shape
