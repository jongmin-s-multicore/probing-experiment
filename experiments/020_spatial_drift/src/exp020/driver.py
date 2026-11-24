"""Pure helper functions of the main-run Colab driver (colab/colab_cli_main.py): resume / size checks, disk check, refusal without the approval flags, validity of a finished extraction.
No torch, no Drive access here (testable on CPU)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CACHE_FILES = ["tokens_dino.npy", "frames_u8.npy", "mask_feat.npy", "actions_raw.npy", "episodes.json", "meta.json", "DONE"]
CKPT_FILES = ["hydra.yaml", "train_manifest.json", "checkpoints/model_latest.pth"]
EXPECTED_CRITERIA = {"slope_drop_min": 0.2, "c1_band": [0.9, 1.1], "c2_band": [0.8, 1.2], "c3_tol": 0.1, "min_valid_readouts": 2}


def run_names(cfg):
    return ["exp002_%s_s%d" % (c, int(s)) for c in cfg["conditions"] for s in cfg["train_seeds"]]


def flag_problems(cfg):
    """Reasons the main run must be refused (empty list = allowed). The main run needs pilot: false and approved.gpu_main_extract: true, and unchanged approved criteria."""
    bad = []
    if cfg.get("pilot") is not False:
        bad.append("config pilot is %r, the main run needs pilot: false" % (cfg.get("pilot"),))
    if cfg.get("approved", {}).get("gpu_main_extract") is not True:
        bad.append("config approved.gpu_main_extract is %r, the main run needs true" % (cfg.get("approved", {}).get("gpu_main_extract"),))
    if cfg.get("criteria") != EXPECTED_CRITERIA:
        bad.append("config criteria differ from the user-approved values: %r" % (cfg.get("criteria"),))
    return bad


def needs_copy(src, dst):
    """True if dst is missing or its size differs from src (resume rule: a present file with matching size is skipped)."""
    src, dst = Path(src), Path(dst)
    return (not dst.is_file()) or dst.stat().st_size != src.stat().st_size


def copy_plan(src_root, dst_root, rel_files):
    """[(src, dst, bytes_to_copy)] for the files that still need copying."""
    out = []
    for r in rel_files:
        s, d = Path(src_root) / r, Path(dst_root) / r
        if needs_copy(s, d):
            out.append((str(s), str(d), s.stat().st_size))
    return out


def disk_ok(free_bytes, need_bytes, margin=1.15):
    return free_bytes >= need_bytes * margin


def extract_valid(npz_path, json_path):
    """A finished extraction = the json meta (written after the npz) exists and the npz is a readable archive containing eval_idx. Anything else is a partial write."""
    import zipfile
    npz_path, json_path = Path(npz_path), Path(json_path)
    if not (npz_path.is_file() and json_path.is_file()):
        return False
    try:
        json.loads(json_path.read_text())
        with zipfile.ZipFile(npz_path) as z:
            if z.testzip() is not None:
                return False
            return "eval_idx.npy" in z.namelist()
    except Exception:
        return False


def clean_partial(npz_path, json_path):
    """Remove a partial extraction (npz and/or json that do not form a valid pair). Returns True if something was removed."""
    removed = False
    if not extract_valid(npz_path, json_path):
        for p in (npz_path, json_path):
            if Path(p).exists():
                Path(p).unlink()
                removed = True
    return removed


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def pack_members(exp_dir_files, forbidden_suffixes=(".pth", "tokens_dino.npy", "frames_u8.npy")):
    """Filter a list of paths for the pack step: no checkpoints, tokens or frames."""
    return [p for p in exp_dir_files if not any(str(p).endswith(s) for s in forbidden_suffixes)]
