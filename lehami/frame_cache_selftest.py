"""CPU selftest of ``lehami/frame_cache.py`` on a tiny fake PushT dataset with real mp4 files.

    python -m lehami.frame_cache_selftest

Needs decord, av (to write the mp4s), einops and torchvision for the full run (the thread0 environment has decord,
einops and torchvision; ``av`` or ``imageio`` + ``imageio-ffmpeg`` write the videos). Without decord / a video writer
the tests that need real videos are reported as SKIPPED and the cache reading path is tested with synthetic arrays
and an injected decoder.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import pickle
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import frame_cache as fc

REPO = Path(__file__).resolve().parents[1]
RESULTS = {"pass": 0, "fail": 0, "skip": 0}


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS["pass" if condition else "fail"] += 1
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not condition else ""), flush=True)


def skip(name: str, why: str) -> None:
    RESULTS["skip"] += 1
    print(f"  SKIP  {name}  [{why}]", flush=True)


def have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def write_video(path: Path, frames: np.ndarray) -> None:
    import av

    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=10)
    stream.height, stream.width, stream.pix_fmt = frames.shape[1], frames.shape[2], "yuv420p"
    for frame in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def make_fake_pusht(root: Path, lengths: dict, h: int = 48, w: int = 64, seed: int = 0) -> Path:
    """``root/{train,val}``: states, rel_actions, velocities, seq_lengths and ``obses/episode_XXX.mp4``."""
    rng = np.random.RandomState(seed)
    for split, lens in lengths.items():
        d = root / split
        (d / "obses").mkdir(parents=True)
        n, tmax = len(lens), max(lens) + 2
        torch.save(torch.from_numpy(rng.randn(n, tmax, 5).astype(np.float32) * 50 + 100), d / "states.pth")
        torch.save(torch.from_numpy(rng.randn(n, tmax, 2).astype(np.float32) * 5), d / "rel_actions.pth")
        torch.save(torch.from_numpy(rng.randn(n, tmax, 2).astype(np.float32)), d / "velocities.pth")
        with open(d / "seq_lengths.pkl", "wb") as handle:
            pickle.dump(list(lens), handle)
        for i, length in enumerate(lens):
            base = rng.randint(0, 255, (1, h, w, 3))
            frames = np.clip(base + rng.randint(-40, 40, (length, h, w, 3)), 0, 255).astype(np.uint8)
            write_video(d / "obses" / f"episode_{i:03d}.mp4", frames)
    return root


def run_cli(args) -> tuple:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            code = fc.main(args)
        except SystemExit as error:  # argparse
            code = error.code
    return code, buffer.getvalue()


def write_config(path: Path, data_path: Path, cache_dir: Path, required: bool = True) -> Path:
    import yaml

    spec = {
        "type": "thread0", "frameskip": 2, "image_size": 32, "encoder": "dinov2_vits14",
        "loader": "datasets.pusht_dset.load_pusht_slice_train_val",
        "loader_kwargs": {"data_path": str(data_path), "n_rollout": None, "normalize_action": True, "with_velocity": True},
        "frame_cache": {"dir": str(cache_dir), "required": required},
        "env": {"name": "pusht"}, "plan": {"base": "plan_pusht.yaml"},
    }
    cfg = {"name": "selftest", "seeds": [0], "output_dir": "outputs_selftest", "thread0_dir": "thread0",
           "model": {"history": 2}, "train": {"rollout_horizon": 2}, "datasets": {"pusht": spec}}
    path.write_text(yaml.safe_dump(cfg))
    return path


# ------------------------------------------------------------------------------------------------ no-decord tests


def test_reading_path_synthetic(tmp: Path) -> None:
    """Container format, reading, atomic write and status without any video library."""
    print("synthetic reading path")
    split = tmp / "cache" / "train"
    split.mkdir(parents=True)
    rng = np.random.RandomState(0)
    arr = rng.randint(0, 255, (7, 6, 8, 3)).astype(np.uint8)
    arr[2] = 7  # a constant frame compresses to a different length than noise
    fc.write_episode_atomic(fc.ep_file(split, 3), arr)
    check("atomic write leaves no tmp file", not list(split.glob("*.tmp.*")))
    cache = fc.EpisodeCache(str(split))
    got = cache.read(3, [0, 2, 6])
    check("read returns uint8 torch tensor equal to the source frames",
          got.dtype == torch.uint8 and np.array_equal(got.numpy(), arr[[0, 2, 6]]))
    check("read returns a writable copy", got.numpy().flags.writeable)
    check("frames in any order, repeated frames", np.array_equal(cache.read_np(3, [6, 0, 0, 2]), arr[[6, 0, 0, 2]]))
    check("whole episode round trip, num_frames", np.array_equal(cache.read_np(3, range(7)), arr) and cache.num_frames(3) == 7)
    try:
        cache.read_np(3, [7])
        check("frame index out of range raises IndexError", False)
    except IndexError:
        check("frame index out of range raises IndexError", True)
    # edge cases: T = 1, 1x1 frames, frames of different compressibility
    one = rng.randint(0, 255, (1, 5, 5, 3)).astype(np.uint8)
    fc.write_episode_atomic(fc.ep_file(split, 5), one)
    tiny = np.zeros((3, 1, 1, 3), dtype=np.uint8)
    fc.write_episode_atomic(fc.ep_file(split, 6), tiny)
    check("T = 1 episode: offsets (2 entries) and read", fc._episode_done(fc.ep_file(split, 5), 1) == (1, 5, 5, 3)
          and np.array_equal(cache.read_np(5, [0]), one) and cache.num_frames(5) == 1)
    check("1x1 frames round trip", np.array_equal(cache.read_np(6, [0, 1, 2]), tiny))
    check("lossless on all-zero / all-255 / noise frames",
          all(np.array_equal(fc.EpisodeCache(str(split)).read_np(i, [0]), a[:1]) for i, a in
              ((8, np.full((1, 4, 4, 3), 255, np.uint8)), (9, np.zeros((1, 4, 4, 3), np.uint8)),
               (10, rng.randint(0, 255, (1, 64, 64, 3)).astype(np.uint8)))
              if fc.write_episode_atomic(fc.ep_file(split, i), a)))
    check("episode done detection (right T, wrong T, missing file)", fc._episode_done(fc.ep_file(split, 3), 7) == (7, 6, 8, 3)
          and fc._episode_done(fc.ep_file(split, 3), 8) is None and fc._episode_done(fc.ep_file(split, 4), 7) is None)
    raw = fc.ep_file(split, 3).read_bytes()
    fc.ep_file(split, 11).write_bytes(raw[:-5])
    check("truncated file is not 'done'", fc._episode_done(fc.ep_file(split, 11), 7) is None)
    fc.ep_file(split, 12).write_bytes(b"garbage" * 20)
    check("garbage file is not 'done'", fc._episode_done(fc.ep_file(split, 12), 7) is None)
    try:
        cache.read_np(4, [0])
        check("missing episode file raises (no fallback)", False)
    except FileNotFoundError as error:
        check("missing episode file raises (no fallback)", "no fallback" in str(error))
    check("no manifest -> problem", bool(fc.split_status(str(tmp / "cache"), str(tmp), "train", None)))
    check("settings: null / absent -> None", fc.settings({"frame_cache": None}) is None and fc.settings({}) is None)
    check("cpu_quota >= 1", fc.cpu_quota() >= 1)
    # injected decoder: the build writes what the decoder returns, including T = 1; the disk guard aborts cleanly
    data = tmp / "fake_data"
    (data / "train" / "obses").mkdir(parents=True)
    lens = [1, 5, 4, 1, 3, 2]
    with open(data / "train" / "seq_lengths.pkl", "wb") as handle:
        pickle.dump(lens, handle)
    for i in range(len(lens)):
        (data / "train" / "obses" / f"episode_{i:03d}.mp4").write_bytes(b"x")
    original, original_free = fc.decode_episode, fc.free_bytes
    fc.decode_episode = lambda path, n: np.full((n, 4, 4, 3), n, dtype=np.uint8)
    try:
        fc.free_bytes = lambda path: 0
        res = fc.build_split(data, tmp / "cache3", "train", workers=1, min_free=1)
        check("disk below margin -> clean abort: no manifest, nothing built, aborted flag",
              res["aborted"] and not res["complete"] and fc.read_manifest(tmp / "cache3" / "train") is None and res["built"] == 0)
        fc.free_bytes = original_free
        res = fc.build_split(data, tmp / "cache2", "train", workers=1)
    finally:
        fc.decode_episode, fc.free_bytes = original, original_free
    check("build with injected decoder (T = 1 included) completes, manifest says so",
          res["complete"] and fc.split_status(str(tmp / "cache2"), str(data), "train", None) == [])
    man = fc.read_manifest(tmp / "cache2" / "train")
    check("manifest: format, compression, compressed bytes = bytes on disk",
          man["format"] == fc.FORMAT and man["compression"] == fc.COMPRESSION
          and man["compressed_bytes"] == sum(f.stat().st_size for f in (tmp / "cache2" / "train").glob("ep_*.zfr")))
    check("T = 1 episode read back from the built cache",
          np.array_equal(fc.EpisodeCache(str(tmp / "cache2" / "train")).read_np(0, [0]), np.full((1, 4, 4, 3), 1, np.uint8)))


# ------------------------------------------------------------------------------------------------ real-video tests


def test_full(tmp: Path) -> None:
    print("real mp4 / decord / thread0")
    import yaml  # noqa: F401

    lengths = {"train": [14, 17, 12, 20, 15], "val": [13, 16, 18]}
    data = make_fake_pusht(tmp / "data" / "pusht_noise", lengths)
    cache_dir = tmp / "cache" / "pusht_noise"
    config = write_config(tmp / "config.yaml", data, cache_dir)
    base = ["--config", str(config), "--dataset", "pusht", "--margin-gb", "0"]

    code, out = run_cli(base + ["--dry-run"])
    h, w = 48, 64
    proj = fc.projection(data, ["train", "val"], 0)
    check("dry run exit 0, prints projection, writes nothing", code == 0 and "projection train" in out and not cache_dir.exists())
    check("raw size = sum(T) * H * W * 3", proj["raw_bytes"] == sum(sum(v) for v in lengths.values()) * h * w * 3,
          str(proj["raw_bytes"]))

    code, out = run_cli(base + ["--margin-gb", "1e9"])  # later --margin-gb wins
    check("estimate x 1.5 above free disk minus margin -> refused (exit 3), nothing written",
          code == 3 and "REFUSED" in out and not cache_dir.exists())

    problems = []
    from .benchmarks import Thread0Benchmark

    spec = yaml.safe_load(config.read_text())["datasets"]["pusht"]
    bench = Thread0Benchmark(spec, 0, str(REPO / "thread0"))
    problems = bench.check(["train", "evaluate"])
    check("--check: missing cache is a PROBLEM", any("frame cache" in p for p in problems), str(problems))
    try:
        bench.train_loaders(4, 2, 0)
        check("stage fails when the required cache is missing", False)
    except RuntimeError as error:
        check("stage fails when the required cache is missing", "frame cache is required" in str(error))
    optional = dict(spec, frame_cache={"dir": str(cache_dir), "required": False})
    check("required: false and missing -> check has no cache problem",
          not any("frame cache" in p for p in Thread0Benchmark(optional, 0, str(REPO / "thread0")).check(["train"])))

    code, out = run_cli(base + ["--workers", "2"])
    files = sorted(cache_dir.glob("*/ep_*.zfr"))
    check("build exit 0, 8 episode files", code == 0 and len(files) == 8, out[-300:])
    check("no tmp files after build", not list(cache_dir.glob("*/*.tmp.*")))
    man = fc.read_manifest(cache_dir / "train")
    check("manifest: complete, uint8, shape, bytes, source stats",
          man["complete"] and man["dtype"] == "uint8" and man["frame_shapes"] == [[h, w, 3]] and man["n_episodes"] == 5
          and man["total_frames"] == sum(lengths["train"]) and len(man["source"]["mtime_ns"]) == 5
          and man["total_bytes"] == sum(f.stat().st_size for f in (cache_dir / "train").glob("ep_*.zfr")))

    est = fc.projection(data, ["train", "val"], 0)
    actual = sum(f.stat().st_size for f in cache_dir.glob("*/ep_*.zfr"))
    check("estimated size (sample covers all 8 episodes) within 2% of the written size", abs(est["total_bytes"] - actual) <= 0.02 * actual,
          f"{est['total_bytes']} vs {actual}")
    check("compressed cache is smaller than raw", actual < est["raw_bytes"])

    # resume: delete two episodes and the manifest, leave a stale tmp file; the others must not be rewritten
    kept = {f.name: f.stat().st_mtime_ns for f in (cache_dir / "train").glob("ep_*.zfr")}
    time.sleep(0.05)
    (cache_dir / "train" / "ep_000001.zfr").unlink()
    (cache_dir / "train" / "ep_000004.zfr").unlink()
    (cache_dir / "train" / "manifest.json").unlink()
    (cache_dir / "train" / "ep_000002.zfr.tmp.999").write_bytes(b"partial")
    check("incomplete cache (no manifest) is not usable", bool(fc.split_status(str(cache_dir), str(data), "train", None)))
    code, out = run_cli(base + ["--workers", "2"])
    after = {f.name: f.stat().st_mtime_ns for f in (cache_dir / "train").glob("ep_*.zfr")}
    check("resume: exit 0, 2 rebuilt, 3 skipped, stale tmp removed",
          code == 0 and "built 2, skipped 3" in out and not list((cache_dir / "train").glob("*.tmp.*")), out[-400:])
    check("resume: finished episodes untouched", all(after[n] == kept[n] for n in kept if n not in ("ep_000001.zfr", "ep_000004.zfr")))

    code, out = run_cli(base + ["--verify", "30", "--seed", "1"])
    check("verify (frames + dataset items) passes with exact equality", code == 0 and "PASSED" in out, out[-500:])

    # direct, independent equality of the whole cache against decord
    exact = True
    for split, lens in lengths.items():
        for i, n in enumerate(lens):
            ref = fc.decode_episode(str(fc.source_video(data, split, i)), n)
            exact &= bool(np.array_equal(ref, fc.EpisodeCache(str(cache_dir / split)).read_np(i, range(n))))
    check("every cached episode equals the decord decode", exact)

    # corrupt one pixel -> verify must fail (K large enough to hit all episodes with whole-episode samples)
    victim = fc.ep_file(cache_dir / "val", 1)
    cache_val = fc.EpisodeCache(str(cache_dir / "val"))
    arr = cache_val.read_np(1, range(cache_val.num_frames(1)))
    arr[0, 0, 0, 0] ^= 1
    fc.write_episode_atomic(victim, arr)
    code, out = run_cli(base + ["--verify", "60", "--verify-items", "0", "--seed", "2"])
    check("verify detects a one-bit difference (non-zero exit)", code != 0 and "MISMATCH" in out, out[-300:])
    code, out = run_cli(base)  # rebuild must notice nothing (file looks complete) -> restore by deleting
    victim.unlink()
    run_cli(base + ["--workers", "2"])
    code, out = run_cli(base + ["--verify", "60", "--verify-items", "0", "--seed", "2"])
    check("after rebuilding the corrupted episode verify passes again", code == 0, out[-200:])

    # benchmark level
    check("--check passes with a complete cache", Thread0Benchmark(spec, 0, str(REPO / "thread0")).check(["train", "evaluate"]) == [])
    test_dataset_equality(spec, data)
    test_loader_equality(spec, tmp)

    # stale source: touching a source video makes --check report it
    src = fc.source_video(data, "val", 0)
    os.utime(src, (time.time() + 100, time.time() + 100))
    problems = Thread0Benchmark(spec, 0, str(REPO / "thread0")).check(["evaluate"])
    check("--check reports a changed source video", any("changed or missing" in p for p in problems), str(problems))


def _unpatch() -> None:
    fc.uninstall_class_patch()


def test_dataset_equality(spec: dict, data: Path) -> None:
    """Cached vs uncached ``TrajSlicerDataset`` / ``PushTDataset`` items on the fake data, every index."""
    import importlib

    from .benchmarks import expand_env, use_thread0
    from .train import set_seed

    use_thread0(REPO / "thread0")
    from datasets.img_transforms import default_transform

    module, _, attr = spec["loader"].rpartition(".")
    loader = getattr(importlib.import_module(module), attr)

    def build():
        set_seed(0)
        return loader(transform=default_transform(32), num_hist=4, num_pred=0, frameskip=2, **expand_env(spec["loader_kwargs"]))

    def flat(item):
        return [item[0]["visual"], item[0]["proprio"], item[1], item[2]]

    def same(a, b):
        return all(torch.equal(x, y) and x.dtype == y.dtype and x.shape == y.shape for x, y in zip(a, b))

    _unpatch()
    slices, trajs = build()
    ref = {k: [flat(slices[k][j]) for j in range(len(slices[k]))] for k in ("train", "valid")}
    ref_full = {k: [flat(trajs[k][j]) for j in range(len(trajs[k]))] for k in ("train", "valid")}
    ref_arbitrary = [trajs["valid"].get_frames(1, [0, 3, 9]), trajs["valid"].get_frames(2, range(5, 12))]
    ref_arbitrary = [flat((o, a, s)) for o, a, s, _ in ref_arbitrary]

    slices2, trajs2, active = fc.attach(*build(), spec, ("train", "valid"))
    check("attach reports active", active)
    check("wrapper keeps slice order, length and attributes",
          all(len(slices2[k]) == len(slices[k]) and np.array_equal(slices2[k].slices, slices[k].slices)
              and slices2[k].action_dim == slices[k].action_dim and slices2[k].proprio_dim == slices[k].proprio_dim
              and slices2[k].state_dim == slices[k].state_dim for k in ("train", "valid")))
    check("CachedSlices[i] == uncached TrajSlicerDataset[i] bit-identical, all %d + %d slices" % (len(slices["train"]), len(slices["valid"])),
          all(same(ref[k][j], flat(slices2[k][j])) for k in ref for j in range(len(ref[k]))))
    check("class-patched PushTDataset[i] (full episode, plan path) bit-identical",
          all(same(ref_full[k][j], flat(trajs2[k][j])) for k in ref_full for j in range(len(ref_full[k]))))
    got = [trajs2["valid"].get_frames(1, [0, 3, 9]), trajs2["valid"].get_frames(2, range(5, 12))]
    check("class-patched get_frames with arbitrary frame lists bit-identical", all(same(r, flat((o, a, s))) for r, (o, a, s, _) in zip(ref_arbitrary, got)))
    # the unregistered path still decodes
    _unpatch()
    slices3, _ = build()
    check("after uninstall the original decord path is back", same(ref["train"][0], flat(slices3["train"][0])))

    # required cache + n_rollout smaller than the cache: first n episodes
    spec_n = dict(spec, loader_kwargs=dict(spec["loader_kwargs"], n_rollout=2))
    slices4, trajs4, active = fc.attach(*(lambda: (set_seed(0), loader(transform=default_transform(32), num_hist=4, num_pred=0, frameskip=2, **expand_env(spec_n["loader_kwargs"])))[1])(), spec_n, ("train", "valid"))
    check("n_rollout < cache size works (cache indexed by episode)", active and len(trajs4["train"]) == 2)
    _unpatch()


def test_loader_equality(spec: dict, tmp: Path) -> None:
    """DataLoader batches (workers, shuffling) cached vs uncached through ``Thread0Benchmark``."""
    from .benchmarks import Thread0Benchmark

    def batches(use_cache: bool, workers: int):
        _unpatch()
        s = dict(spec) if use_cache else {k: v for k, v in spec.items() if k != "frame_cache"}
        bench = Thread0Benchmark(s, 0, str(REPO / "thread0"))
        torch.manual_seed(123)
        train, val = bench.train_loaders(4, 3, workers)
        out = [b for _, b in zip(range(5), train)] + [b for _, b in zip(range(3), val)]
        ev = [b for _, b in zip(range(3), bench.eval_loader(4, 3, workers))]
        return out + ev, len(train.dataset), len(val.dataset)

    a, na, nb = batches(False, 0)
    b, ma, mb = batches(True, 2)
    check("train/val/eval loader batches identical (shuffle, 2 workers), same dataset sizes",
          (na, nb) == (ma, mb) and len(a) == len(b) and all(
              torch.equal(x["obs"], y["obs"]) and torch.equal(x["actions"], y["actions"]) for x, y in zip(a, b)))
    _unpatch()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="frame_cache_selftest_"))
    try:
        try:
            test_reading_path_synthetic(tmp)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            check("synthetic reading path ran", False)
        need = {"decord": have("decord"), "einops": have("einops"), "torchvision": have("torchvision"),
                "av": have("av")}
        if not all(need.values()):
            skip("real mp4 / dataset / verify / resume tests", f"missing packages: {[k for k, v in need.items() if not v]}")
        else:
            try:
                test_full(tmp)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                check("real-video tests ran without an exception", False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"frame_cache selftest: {RESULTS['pass']} passed, {RESULTS['fail']} failed, {RESULTS['skip']} skipped")
    return 1 if RESULTS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
