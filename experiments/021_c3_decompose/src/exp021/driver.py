"""Pure helpers of the Colab drivers (no torch, no Drive access): reuse 020 driver helpers, add the 021 refusal rule, per-file sha256 manifest for the pack step."""
from __future__ import annotations

import json
from pathlib import Path

from . import base as B
from exp020.driver import CACHE_FILES, CKPT_FILES, needs_copy, copy_plan, disk_ok, extract_valid, clean_partial, sha256, pack_members  # noqa: F401


def run_names(cfg):
    return ["exp002_%s_s%d" % (c, int(s)) for c in cfg["conditions"] for s in cfg["train_seeds"]]


def flag_problems(cfg, cfg20=None):
    return B.flag_problems(cfg, cfg20)


def sha_manifest(root, rel_files):
    """{relative path: {"bytes", "sha256"}} for files that exist under root."""
    root = Path(root)
    out = {}
    for r in rel_files:
        p = root / r
        if p.is_file():
            out[r] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return out


def list_files(root, rel_dirs):
    root = Path(root)
    out = []
    for d in rel_dirs:
        p = root / d
        if p.is_file():
            out.append(d)
        elif p.is_dir():
            out += sorted(str(q.relative_to(root)) for q in p.rglob("*") if q.is_file())
    return out
