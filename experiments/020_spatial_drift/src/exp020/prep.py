"""Prep stages (no model): cache checks, patch coverage of the REAL masks (cov.npy), fitting of the readouts' source-episode parameters (prototype / f-map / threshold / kNN bank),
the smoke mini cache (range reads from Drive through an injectable fetch function) and the action statistics of the 6 checkpoints."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json, K_FRAMES, P_TOK, GRID, PATCH_PX
from . import readouts as RO


# ------------------------------------------------------------------------------------------------ cache checks
def check_cache(td, expect_k=K_FRAMES):
    """Assert the file contents assumed by the code (shapes, dtypes, rows). Returns a dict of the facts."""
    td = Path(td)
    rows = read_json(td / "episodes.json")
    E = len(rows)
    tok = np.load(td / "tokens_dino.npy", mmap_mode="r")
    fr = np.load(td / "frames_u8.npy", mmap_mode="r")
    mf = np.load(td / "mask_feat.npy", mmap_mode="r")
    ac = np.load(td / "actions_raw.npy", mmap_mode="r")
    assert tok.shape == (E, expect_k, P_TOK, B.D_VIS) and tok.dtype == np.float16, "tokens_dino %s %s" % (tok.shape, tok.dtype)
    assert fr.shape == (E, expect_k, 224, 224, 3) and fr.dtype == np.uint8, "frames_u8 %s %s" % (fr.shape, fr.dtype)
    assert mf.shape == (E, expect_k, 3), "mask_feat %s" % (mf.shape,)
    assert ac.shape == (E, 60, 6), "actions_raw %s" % (ac.shape,)
    need = {"part", "level", "rank_in_level", "name", "split"}
    assert all(need <= set(r) for r in rows), "episodes.json rows lack %s" % (need,)
    assert set(r["part"] for r in rows) <= {"train", "test"}
    return {"n_rows": E, "n_test": sum(r["part"] == "test" for r in rows), "n_train": sum(r["part"] == "train" for r in rows),
            "levels_test": sorted(set(r["level"] for r in rows if r["part"] == "test")), "levels_train": sorted(set(r["level"] for r in rows if r["part"] == "train"))}


# ------------------------------------------------------------------------------------------------ coverage
def patch_cov(mask):
    """bool (224,224) -> (196,) fraction of mask pixels in every 16x16 patch (row-major 14x14, the token order of the encoder)."""
    m = np.asarray(mask, np.float32).reshape(GRID, PATCH_PX, GRID, PATCH_PX)
    return m.mean((1, 3)).reshape(-1)


def compute_cov(frames_mm, mask_fn, progress=None):
    """frames (E,13,224,224,3) uint8 (memmap ok) -> cov (E,13,196) float16 (values k/256 are exact in fp16)."""
    E, K = frames_mm.shape[:2]
    out = np.zeros((E, K, P_TOK), np.float16)
    for e in range(E):
        for k in range(K):
            out[e, k] = patch_cov(mask_fn(np.asarray(frames_mm[e, k])))
        if progress and (e + 1) % 100 == 0:
            progress(e + 1, E)
    return out


# ------------------------------------------------------------------------------------------------ fit
def _chunks(tokens_mm, cov, eps, n_eps=16):
    for a in range(0, len(eps), n_eps):
        ii = eps[a:a + n_eps]
        t = np.asarray(tokens_mm[ii], np.float32).reshape(-1, P_TOK, B.D_VIS)
        yield t, np.asarray(cov[ii], np.float32).reshape(-1, P_TOK)


def source_sets(rows):
    """{name: list of row indices}: test rows with fold 0 / fold 1 (all levels) and the train-part ind rows."""
    folds = B.fold_of(rows)
    out = {"all9_f0": [i for i, r in enumerate(rows) if r["part"] == "test" and folds[i] == 0],
           "all9_f1": [i for i, r in enumerate(rows) if r["part"] == "test" and folds[i] == 1],
           "ind_train": [i for i, r in enumerate(rows) if r["part"] == "train" and r["level"] == "ind"]}
    return out


def assert_source_disjoint(rows, ss):
    """Runtime split assertions: fold-0 and fold-1 source sets are disjoint, the ind source comes only from the train part, no (split, name) is in both a train and a test row, and an
    evaluated episode (fold g) is never in the source set that is used for it (the set of fold 1-g)."""
    f0, f1, ind = set(ss["all9_f0"]), set(ss["all9_f1"]), set(ss["ind_train"])
    assert not (f0 & f1), "fold source sets overlap"
    assert all(rows[i]["part"] == "train" and rows[i]["level"] == "ind" for i in ind), "ind source contains non-train/non-ind rows"
    assert all(rows[i]["part"] == "test" for i in f0 | f1)
    tr = {(r["split"], r["name"]) for r in rows if r["part"] == "train"}
    te = {(r["split"], r["name"]) for r in rows if r["part"] == "test"}
    assert not (tr & te), "an episode is in both the train and the test part of the cache"
    folds = B.fold_of(rows)
    for i, r in enumerate(rows):
        if r["part"] == "test":
            assert i not in ss["all9_f%d" % (1 - folds[i])], "evaluated episode %d is in its own source set" % i
    return True


def fit_all(cfg, rows, tokens_mm, cov, bank_patches=None, log_fn=log):
    """Parameters of every readout from the source sets. Params set index = the fold of the SOURCE episodes; an evaluated episode of fold g uses set 1-g (all9 prototype and bank).
    Returns (arrays dict for npz, meta dict)."""
    rp_cfg, rk_cfg = cfg["readout_impl"]["rp"], cfg["readout_impl"]["rk"]
    ss = source_sets(rows)
    assert_source_disjoint(rows, ss)
    arrs, meta = {}, {"source_sets": {k: len(v) for k, v in ss.items()}, "rp": {}, "rk": {}}
    for k, v in ss.items():
        if k.startswith("all9") and len(v) == 0:
            raise ValueError("source set %s is empty" % k)
    fits = [RO.fit_rp(lambda e=ss["all9_f%d" % f]: _chunks(tokens_mm, cov, e), rp_cfg) for f in (0, 1)]
    arrs["rp_all9_mu_fg"] = np.stack([f["mu_fg"] for f in fits])
    arrs["rp_all9_mu_bg"] = np.stack([f["mu_bg"] for f in fits])
    arrs["rp_all9_ky"] = np.stack([f["ky"] for f in fits])
    arrs["rp_all9_tau"] = np.array([f["tau"] for f in fits])
    meta["rp"]["all9"] = [{k: v for k, v in f.items() if k not in ("mu_fg", "mu_bg", "ky")} for f in fits]
    if ss["ind_train"]:
        f = RO.fit_rp(lambda: _chunks(tokens_mm, cov, ss["ind_train"]), rp_cfg)
        arrs["rp_ind_mu_fg"], arrs["rp_ind_mu_bg"], arrs["rp_ind_ky"], arrs["rp_ind_tau"] = f["mu_fg"][None], f["mu_bg"][None], f["ky"][None], np.array([f["tau"]])
        meta["rp"]["ind"] = [{k: v for k, v in f.items() if k not in ("mu_fg", "mu_bg", "ky")}]
    M = int(bank_patches or rk_cfg["bank_patches"])
    for f in (0, 1):
        eps = ss["all9_f%d" % f]
        bank, bc = RO.sample_bank(lambda e: tokens_mm[e], lambda e: cov[e], eps, K_FRAMES, M, int(rk_cfg["seed"]) + f)
        arrs["rk_bank_%d" % f], arrs["rk_cov_%d" % f] = bank, bc
        meta["rk"]["fold%d" % f] = {"bank_patches": int(len(bank)), "mean_cov": float(np.asarray(bc, np.float32).mean()), "frac_cov_ge_half": float((np.asarray(bc, np.float32) >= 0.5).mean())}
    log_fn("fit done: %s" % json.dumps(meta)[:600])
    return arrs, meta


# ------------------------------------------------------------------------------------------------ prep stage
def run_prep(cfg, cfg2, paths, smoke):
    from .readouts import make_mask_fn
    td = B.tokens_dir(paths)
    facts = check_cache(td)
    log("cache facts: %s" % facts)
    cd = B.cache020_dir(paths, smoke)
    cd.mkdir(parents=True, exist_ok=True)
    rows = read_json(td / "episodes.json")
    frames = np.load(td / "frames_u8.npy", mmap_mode="r")
    tokens = np.load(td / "tokens_dino.npy", mmap_mode="r")
    mf = np.load(td / "mask_feat.npy")
    t0 = time.time()
    cov = compute_cov(frames, make_mask_fn(cfg2["mask"]), progress=lambda a, b: log("cov %d/%d" % (a, b)))
    diff = np.abs(cov.astype(np.float64).sum(-1) * 256.0 - mf[..., 0].astype(np.float64))
    log("coverage vs mask_feat area: max abs diff %.4f px, mean %.6f" % (diff.max(), diff.mean()))
    assert diff.max() <= 1.0, "patch coverage sums disagree with the cached mask areas (mask rule or frame dims differ): max %.3f px" % diff.max()
    np.save(cd / "cov.npy", cov)
    t_cov = time.time() - t0
    t0 = time.time()
    arrs, meta = fit_all(cfg, rows, tokens, cov, bank_patches=(cfg["smoke"]["bank_patches"] if smoke else None))
    np.savez(cd / "readout_params.npz", **arrs)
    meta.update({"cache_facts": facts, "seconds_cov": t_cov, "seconds_fit": time.time() - t0, "cov_vs_mask_feat_max_abs_diff_px": float(diff.max()), "smoke": bool(smoke),
                 "config_sha256": B.config_sha256(cfg)})
    write_json(meta, cd / "prep_meta.json")
    (cd / "DONE").write_text("ok\n")
    log("prep done: %s (cov %.0fs, fit %.0fs)" % (cd, t_cov, meta["seconds_fit"]))
    return 0


# ------------------------------------------------------------------------------------------------ smoke mini cache (range reads)
def rclone_fetch(remote_path, offset, count, timeout=600, retries=6):
    """Range read through rclone (stdout captured to memory; no pipe to `head`, which hung in testing). Retries with back-off on failures (Drive rate limit 403 was seen on 2026-11-24)."""
    last = ""
    for a in range(retries):
        r = subprocess.run(["rclone", "cat", remote_path, "--offset", str(int(offset)), "--count", str(int(count))], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        if r.returncode == 0 and len(r.stdout) == count:
            return r.stdout
        last = "rc %d, %d bytes: %s" % (r.returncode, len(r.stdout), r.stderr[-200:])
        log("rclone range read failed (attempt %d/%d): %s" % (a + 1, retries, last))
        time.sleep(min(60, 5 * 2 ** a))
    raise RuntimeError("rclone cat %s offset %d count %d failed after %d attempts: %s" % (remote_path, offset, count, retries, last))


def npy_header(fetch, path):
    """(shape, dtype, header_len) of a remote .npy via a 1 KB range read."""
    import io
    b = io.BytesIO(fetch(path, 0, 1024))
    ver = np.lib.format.read_magic(b)
    shape, fo, dt = (np.lib.format.read_array_header_1_0(b) if ver == (1, 0) else np.lib.format.read_array_header_2_0(b))
    return shape, np.dtype(dt), b.tell()


def select_mini_rows(rows, ranks_per_level, ind_train_n):
    """test rows with rank_in_level < ranks_per_level (all levels) + the first ind_train_n part=train ind rows, in original order."""
    sel = [i for i, r in enumerate(rows) if (r["part"] == "test" and r["rank_in_level"] < ranks_per_level) or (r["part"] == "train" and r["level"] == "ind" and r["rank_in_level"] < ind_train_n)]
    return sel


def build_mini(cfg, out_dir, fetch, remote, fetch_small=None):
    """Mini cache in out_dir/q1_tokens from range reads. fetch(path, offset, count) -> bytes (rclone_fetch for Drive). Small files are read fully with count = their size."""
    out = Path(out_dir) / "q1_tokens"
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(fetch_small(remote + "/episodes.json"))
    sel = select_mini_rows(rows, cfg["smoke"]["mini_ranks_per_level"], cfg["smoke"]["mini_ind_train"])
    new_rows = []
    for j, i in enumerate(sel):
        r = dict(rows[i])
        r["orig_id"], r["id"] = rows[i].get("id", i), j
        new_rows.append(r)
    write_json(new_rows, out / "episodes.json")
    for name in ("mask_feat", "actions_raw"):
        shape, dt, hl = npy_header(fetch, "%s/%s.npy" % (remote, name))
        per = int(np.prod(shape[1:])) * dt.itemsize
        arr = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=dt, shape=(len(sel),) + tuple(shape[1:]))
        for j, i in enumerate(sel):
            arr[j] = np.frombuffer(fetch("%s/%s.npy" % (remote, name), hl + i * per, per), dtype=dt).reshape(shape[1:])
        arr.flush()
    for name in ("tokens_dino", "frames_u8"):
        shape, dt, hl = npy_header(fetch, "%s/%s.npy" % (remote, name))
        per = int(np.prod(shape[1:])) * dt.itemsize
        arr = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=dt, shape=(len(sel),) + tuple(shape[1:]))
        for j, i in enumerate(sel):
            arr[j] = np.frombuffer(fetch("%s/%s.npy" % (remote, name), hl + i * per, per), dtype=dt).reshape(shape[1:])
        arr.flush()
        log("mini %s: %d episodes" % (name, len(sel)))
    meta = json.loads(fetch_small(remote + "/meta.json"))
    meta["mini"] = {"selected_orig_rows": sel, "ranks_per_level": cfg["smoke"]["mini_ranks_per_level"], "ind_train": cfg["smoke"]["mini_ind_train"]}
    write_json(meta, out / "meta.json")
    (out / "DONE").write_text("ok\n")
    return sel


def rclone_small(path, retries=6):
    last = ""
    for a in range(retries):
        r = subprocess.run(["rclone", "cat", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        if r.returncode == 0:
            return r.stdout.decode()
        last = r.stderr[-200:]
        log("rclone cat failed (attempt %d/%d): %s" % (a + 1, retries, last))
        time.sleep(min(60, 5 * 2 ** a))
    raise RuntimeError("rclone cat %s failed after %d attempts: %s" % (path, retries, last))


# ------------------------------------------------------------------------------------------------ action statistics of the checkpoints' training manifests
def run_stats(cfg, cfg2, manifests_dir, data_root, out_path):
    """mean/std of the raw training actions exactly as ManifestDataset computes them (018 stages.action_stats_from_manifest, imported). manifests_dir/<run>/train_manifest.json."""
    import hashlib
    from exp018.stages import action_stats_from_manifest
    res = {}
    for cond in cfg["conditions"]:
        for s in cfg["train_seeds"]:
            rn = B.run_name(cfg, cond, s)
            rd = Path(manifests_dir) / rn
            mean, std, n = action_stats_from_manifest(rd, data_root, cfg2["data_impl"]["action_dims"])
            res[rn] = {"mean": mean.tolist(), "std": std.tolist(), "n_train_episodes": int(n), "action_dims": list(cfg2["data_impl"]["action_dims"]),
                       "train_manifest_sha256": hashlib.sha256((rd / "train_manifest.json").read_bytes()).hexdigest()}
            log("%s: n_train_episodes %d mean %s" % (rn, n, np.round(mean.numpy(), 4).tolist()))
    write_json(res, out_path)
    return res


# ------------------------------------------------------------------------------------------------ mounted-Drive (local file) variant of the mini cache (additive, 2026-11-24)
def local_fetch(path, offset, count, strict=True):
    """fetch(path, offset, count) for a local / mounted file: seek + read (read only)."""
    with open(path, "rb") as f:
        f.seek(int(offset))
        b = f.read(int(count))
    if strict and len(b) != count:
        raise RuntimeError("short read %s offset %d: %d of %d bytes" % (path, offset, len(b), count))
    return b


def contiguous_runs(sel):
    """sorted row indices -> list of (first, n) runs of consecutive rows."""
    runs = []
    for i in sel:
        if runs and i == runs[-1][0] + runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([int(i), 1])
    return [(a, n) for a, n in runs]


def build_mini_local(cfg, out_dir, root, log_fn=log):
    """Same output as build_mini (same row selection, same files) from files under `root` (e.g. /content/drive/MyDrive/exp002_work/exp002_cache/q1_tokens), reading each run of
    consecutive rows with ONE read. The source files are only opened for reading and are never copied whole."""
    root = Path(root)
    out = Path(out_dir) / "q1_tokens"
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((root / "episodes.json").read_text())
    sel = select_mini_rows(rows, cfg["smoke"]["mini_ranks_per_level"], cfg["smoke"]["mini_ind_train"])
    runs = contiguous_runs(sel)
    new_rows = []
    for j, i in enumerate(sel):
        r = dict(rows[i])
        r["orig_id"], r["id"] = rows[i].get("id", i), j
        new_rows.append(r)
    write_json(new_rows, out / "episodes.json")
    nbytes = 0
    for name in ("mask_feat", "actions_raw", "tokens_dino", "frames_u8"):
        src = root / (name + ".npy")
        shape, dt, hl = npy_header(lambda p_, o, c: local_fetch(p_, o, c, strict=False), str(src))      # header probe may hit EOF on tiny files
        per = int(np.prod(shape[1:])) * dt.itemsize
        arr = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=dt, shape=(len(sel),) + tuple(shape[1:]))
        j = 0
        for first, n in runs:
            arr[j:j + n] = np.frombuffer(local_fetch(str(src), hl + first * per, n * per), dtype=dt).reshape((n,) + tuple(shape[1:]))
            j += n
            nbytes += n * per
        arr.flush()
        log_fn("mini %s: %d rows in %d reads" % (name, len(sel), len(runs)))
    meta = json.loads((root / "meta.json").read_text())
    meta["mini"] = {"selected_orig_rows": sel, "ranks_per_level": cfg["smoke"]["mini_ranks_per_level"], "ind_train": cfg["smoke"]["mini_ind_train"], "source": "mounted files", "bytes_read": nbytes}
    write_json(meta, out / "meta.json")
    (out / "DONE").write_text("ok\n")
    return sel
