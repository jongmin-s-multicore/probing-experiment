"""Experiments 040 / 041: SAC training, collection of the early / mid / late bands, manifest and acceptance check.

    python experiments/040_d1_dmc_cartpole_data/run.py --check | --smoke | --selftest | (full: needs approved: true)

Stages (``outputs/stages/<stage>.json`` marks a finished stage; the same command resumes):

* ``train_agent``  state-input SAC (``lehami/dmc_sac.py``): ``agent/snapshot_<env steps>.pt``, ``agent/snapshots.json``
* ``collect``      one episode per task: 224 x 224 frames of every recorded step (and the first frame), actions, qpos,
                   qvel, rewards. Frames go to ``dataset/frames/ep_<id>.zfr`` (``lehami/frame_cache.py`` container:
                   lossless, zlib per frame), the rest to ``collect_work/ep_<id>.npz``. A finished episode is skipped.
* ``manifest``     meta arrays ``dataset/meta/*.npy``, the goal image ``dataset/goal.png`` (+ ``goal_state.json``), the
                   9 : 1 split stratified by phase, ``dataset/manifest.json`` (episodes, bands, split, sha256 of every file,
                   the total sha256 ``dataset_sha256``, the acceptance checks)
* ``check``        re-reads every file against the manifest and writes ``results.json``

Episode layout: ``T = episode_env_steps / action_repeat`` record steps (250), ``T + 1`` frames, ``T`` actions.
``actions[t]`` is applied between frames ``t`` and ``t + 1`` and ``reward_sum[t]`` / ``reward_last[t]`` are what it
earned (sum over its ``action_repeat`` env steps and the last env step).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("train_agent", "collect", "manifest", "check")
PHASES = ("early", "mid", "late")
MANIFEST_FORMAT = 1
COLLECT_SEED_BASE = 10_000  # env.reset seeds of the collected episodes: base + seed * 1_000_000 + id (not 1000-1019, 2000-2009, 5000-)


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------- policies per band


def distance_to_band(value: float, lo: float, hi: float) -> float:
    return 0.0 if lo <= value <= hi else min(abs(value - lo), abs(value - hi))


def split_evenly(n: int, k: int) -> List[int]:
    """``n`` episodes over ``k`` policies as evenly as possible (the first ``n % k`` get one more)."""
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def assign_policies(snapshots: List[Dict[str, Any]], phases: Dict[str, Any], on_missing: str) -> Dict[str, Any]:
    """Which saved policy plays how many episodes of ``mid`` and ``late`` (spec 5.1).

    * ``mid``: every snapshot whose evaluation return is in ``return_band``; the episodes are split evenly (order of
      env steps). None in the band: the snapshot nearest to the band (ties: the later one) and ``band_missed``.
    * ``late``: the last snapshot (most env steps) with evaluation return >= ``return_min``. None: the snapshot with the
      highest return (ties: the later one) and ``band_missed``.
    """
    if on_missing != "nearest_and_flag":
        raise ValueError(f"unknown on_missing_band {on_missing!r}")
    snaps = sorted(snapshots, key=lambda s: s["env_steps"])
    if not snaps:
        raise ValueError("no saved policy: train_agent has not produced snapshots")
    out: Dict[str, Any] = {}
    mid = phases["mid"]
    lo, hi = (float(x) for x in mid["return_band"])
    inside = [s for s in snaps if lo <= s["eval_return"] <= hi]
    missed = not inside
    if missed:
        best = min(distance_to_band(s["eval_return"], lo, hi) for s in snaps)
        inside = [[s for s in snaps if distance_to_band(s["eval_return"], lo, hi) == best][-1]]
    counts = split_evenly(int(mid["episodes"]), len(inside))
    out["mid"] = {"band_missed": missed, "return_band": [lo, hi], "noise_std": float(mid["action_noise_std"]),
                  "assignment": [{"snapshot": s, "episodes": c} for s, c in zip(inside, counts)]}
    late = phases["late"]
    rmin = float(late["return_min"])
    ok = [s for s in snaps if s["eval_return"] >= rmin]
    missed = not ok
    if missed:
        top = max(s["eval_return"] for s in snaps)
        chosen = [s for s in snaps if s["eval_return"] == top][-1]
    else:
        chosen = ok[-1]  # pick: last
    out["late"] = {"band_missed": missed, "return_min": rmin, "noise_std": float(late["action_noise_std"]),
                   "assignment": [{"snapshot": chosen, "episodes": int(late["episodes"])}]}
    return out


def episode_plan(cfg: Dict[str, Any], snapshots: Optional[List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The ordered list of episodes (ids 0.. in phase order early, mid, late) and the per-phase band information.
    ``snapshots`` may be None only when no phase needs a policy."""
    phases = cfg["collect"]["phases"]
    seed = int(cfg["collect"]["seed"])
    bands = assign_policies(snapshots, phases, cfg["collect"]["on_missing_band"]) if snapshots is not None else {}
    episodes: List[Dict[str, Any]] = []

    def add(phase: str, snap: Optional[Dict[str, Any]], noise: float) -> None:
        i = len(episodes)
        episodes.append({"id": i, "phase": phase, "snapshot_env_steps": None if snap is None else snap["env_steps"],
                         "snapshot_file": None if snap is None else snap["file"], "noise_std": noise,
                         "reset_seed": COLLECT_SEED_BASE + seed * 1_000_000 + i, "rng_seed": seed * 1_000_003 + i})

    for _ in range(int(phases["early"]["episodes"])):
        add("early", None, 0.0)
    for phase in ("mid", "late"):
        for part in bands[phase]["assignment"]:
            for _ in range(part["episodes"]):
                add(phase, part["snapshot"], bands[phase]["noise_std"])
    return episodes, {p: {k: v for k, v in bands[p].items()} for p in bands}


# ---------------------------------------------------------------------------------------------- one episode


_WORKER: Dict[str, Any] = {}


def _worker_init(env_kwargs: Dict[str, Any], agent_dir: str, frames_dir: str, work_dir: str) -> None:
    import torch

    torch.set_num_threads(1)
    from .dmc_env import DmcEnv

    _WORKER.update(env=DmcEnv(seed=0, **env_kwargs), agent_dir=agent_dir, frames_dir=frames_dir, work_dir=work_dir, actors={})


def _episode_done(frames_dir: Path, work_dir: Path, ep_id: int, num_frames: int) -> bool:
    from . import frame_cache as fc

    return (fc._episode_done(fc.ep_file(frames_dir, ep_id), num_frames) is not None
            and (work_dir / f"ep_{ep_id:06d}.npz").is_file())


def collect_episode(task: Dict[str, Any]) -> Dict[str, Any]:
    """Plays one planned episode in this worker process and writes its files. Returns timing numbers."""
    from . import frame_cache as fc
    from .dmc_sac import load_actor

    env = _WORKER["env"]
    frames_dir, work_dir = Path(_WORKER["frames_dir"]), Path(_WORKER["work_dir"])
    ep = task["episode"]
    t_total = env.record_steps
    if _episode_done(frames_dir, work_dir, ep["id"], t_total + 1):
        return {"id": ep["id"], "skipped": True}
    rng = np.random.RandomState(ep["rng_seed"])
    policy: Any = "uniform_random"
    if ep["snapshot_file"] is not None:
        actors = _WORKER["actors"]
        if ep["snapshot_file"] not in actors:
            actors[ep["snapshot_file"]] = load_actor(Path(_WORKER["agent_dir"]) / ep["snapshot_file"])
        actor = actors[ep["snapshot_file"]]
        policy = lambda obs: actor.act(obs, deterministic=True)  # noqa: E731
    t0 = time.perf_counter()
    obs = env.reset(seed=ep["reset_seed"])
    t_render = 0.0
    frames, qpos, qvel = [], [], []

    def grab() -> None:
        nonlocal t_render
        r0 = time.perf_counter()
        frames.append(env.render())
        t_render += time.perf_counter() - r0
        q, v = env.get_state()
        qpos.append(q)
        qvel.append(v)

    grab()
    actions, rsum, rlast = [], [], []
    done = False
    while not done:
        if isinstance(policy, str):
            action = rng.uniform(-1.0, 1.0, size=env.action_dim)
        else:
            action = policy(obs)
            if ep["noise_std"] > 0:
                action = action + ep["noise_std"] * rng.randn(env.action_dim)
        action = np.clip(action, -1.0, 1.0)
        obs, reward_sum, reward_last, _, done = env.step(action)
        actions.append(action)
        rsum.append(reward_sum)
        rlast.append(reward_last)
        grab()
    if len(actions) != t_total or len(frames) != t_total + 1:
        raise RuntimeError(f"episode {ep['id']}: {len(actions)} actions / {len(frames)} frames, expected {t_total} / {t_total + 1}")
    t_play = time.perf_counter() - t0
    frames_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    size = fc.write_episode_atomic(fc.ep_file(frames_dir, ep["id"]), np.stack(frames))
    tmp = work_dir / f"ep_{ep['id']:06d}.tmp.npz"
    np.savez(tmp, actions=np.asarray(actions, np.float32), qpos=np.asarray(qpos, np.float64),
             qvel=np.asarray(qvel, np.float64), reward_sum=np.asarray(rsum, np.float32),
             reward_last=np.asarray(rlast, np.float32))
    tmp.replace(work_dir / f"ep_{ep['id']:06d}.npz")
    return {"id": ep["id"], "skipped": False, "seconds": t_play, "render_seconds": t_render, "frame_bytes": size,
            "frames": len(frames)}


# ---------------------------------------------------------------------------------------------- stages


def paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    out = Path(cfg["output_dir"])
    return {"out": out, "agent": out / "agent", "stages": out / "stages", "dataset": out / "dataset",
            "frames": out / "dataset" / "frames", "meta": out / "dataset" / "meta", "work": out / "collect_work",
            "manifest": out / "dataset" / "manifest.json"}


def env_kwargs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    e = cfg["env"]
    return {"domain": e["domain"], "task": e["task"], "action_repeat": int(e["action_repeat"]),
            "episode_env_steps": int(e["episode_env_steps"]), "image_size": int(e["image_size"]),
            "camera_id": int(e["camera_id"]), "backend": (cfg.get("render") or {}).get("backend")}


def stage_train_agent(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from .dmc_sac import train_agent

    p, a = paths(cfg), cfg["agent"]
    result = train_agent(env_kwargs(cfg), p["agent"], int(a["seed"]), int(a["total_env_steps"]),
                         int(a["snapshot_every_env_steps"]), int(a["eval_episodes_per_snapshot"]),
                         int(a["eval_seed_base"]), sac=a.get("sac"), log=log)
    out = {k: v for k, v in result.items() if k != "snapshots"}
    out["snapshots"] = [{k: s[k] for k in ("env_steps", "file", "eval_return", "eval_return_std")} for s in result["snapshots"]]
    return out


def load_snapshots(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    path = paths(cfg)["agent"] / "snapshots.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the train_agent stage is not done")
    return json.loads(path.read_text())["snapshots"]


def default_workers() -> int:
    from .frame_cache import cpu_quota

    return max(1, min(cpu_quota(), 8))


def stage_collect(cfg: Dict[str, Any], workers: Optional[int] = None) -> Dict[str, Any]:
    p = paths(cfg)
    episodes, bands = episode_plan(cfg, load_snapshots(cfg))
    kwargs = env_kwargs(cfg)
    workers = int(workers or (cfg["collect"].get("workers")) or default_workers())
    workers = max(1, min(workers, len(episodes)))
    t0 = time.time()
    results: List[Dict[str, Any]] = []
    tasks = [{"episode": e} for e in episodes]
    init = (kwargs, str(p["agent"]), str(p["frames"]), str(p["work"]))
    if workers == 1:
        _worker_init(*init)
        for i, task in enumerate(tasks):
            results.append(collect_episode(task))
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                log(f"collect: {i + 1}/{len(tasks)} episodes, {time.time() - t0:.0f} s")
    else:
        import multiprocessing

        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_worker_init, initargs=init) as pool:
            for i, res in enumerate(pool.map(collect_episode, tasks, chunksize=1)):
                results.append(res)
                if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                    log(f"collect: {i + 1}/{len(tasks)} episodes, {time.time() - t0:.0f} s")
    wall = time.time() - t0
    done = [r for r in results if not r["skipped"]]
    frames = sum(r["frames"] for r in done)
    render = sum(r["render_seconds"] for r in done)
    return {"episodes": len(episodes), "episodes_played_now": len(done), "workers": workers, "wall_seconds": wall,
            "frames_rendered_now": frames, "render_seconds_sum_over_workers": render,
            "play_seconds_sum_over_workers": sum(r["seconds"] for r in done),
            "render_frames_per_second_per_worker": frames / render if render else None,
            "frames_per_second_total": frames / wall if wall and frames else None,
            "frame_bytes_now": sum(r["frame_bytes"] for r in done),
            "bytes_per_frame": (sum(r["frame_bytes"] for r in done) / frames) if frames else None,
            "mujoco_gl": os.environ.get("MUJOCO_GL"), "bands": jsonable_bands(bands)}


def jsonable_bands(bands: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for phase, info in bands.items():
        out[phase] = {k: v for k, v in info.items() if k != "assignment"}
        out[phase]["assignment"] = [{"snapshot_env_steps": a["snapshot"]["env_steps"],
                                     "snapshot_eval_return": a["snapshot"]["eval_return"], "episodes": a["episodes"]}
                                    for a in info["assignment"]]
    return out


def stratified_split(episodes: List[Dict[str, Any]], val_fraction: float, seed: int) -> Dict[int, str]:
    """``{episode id: "train" | "val"}``: per phase a seeded permutation, ``round(val_fraction * n)`` episodes to val."""
    rng = np.random.RandomState(seed)
    split: Dict[int, str] = {}
    for phase in PHASES:
        ids = [e["id"] for e in episodes if e["phase"] == phase]
        if not ids:
            continue
        order = rng.permutation(len(ids))
        n_val = int(round(val_fraction * len(ids)))
        if n_val == 0 and len(ids) >= 2 and val_fraction > 0:
            n_val = 1  # tiny (smoke) runs: at least one validation episode per phase; 300 -> 30 is unaffected
        for rank, j in enumerate(order):
            split[ids[int(j)]] = "val" if rank < n_val else "train"
    return split


def acceptance(cfg: Dict[str, Any], episodes: List[Dict[str, Any]], returns: np.ndarray, reward_last: np.ndarray,
               bands: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    """The acceptance checks (spec 5.1, criteria ``A04x``). ``episodes`` in id order, ``returns`` ``(N,)``,
    ``reward_last`` ``(N, T)``."""
    crit = next(iter((cfg.get("criteria") or {}).values()))
    reward_min = float(crit["goal_region"]["reward_min"])
    counts = {ph: sum(1 for e in episodes if e["phase"] == ph) for ph in PHASES}
    late_ids = [e["id"] for e in episodes if e["phase"] == "late"]
    share = float((reward_last >= reward_min).mean())
    late_mean = float(returns[late_ids].mean()) if late_ids else float("nan")
    checks = {
        "episodes_per_phase": {"value": counts, "required": crit["episodes_per_phase"],
                               "passed": counts == {k: int(v) for k, v in crit["episodes_per_phase"].items()}},
        "band_missed": {"value": {p: bands[p]["band_missed"] for p in bands}, "required": crit["band_missed"],
                        "passed": all(bands[p]["band_missed"] == bool(crit["band_missed"]) for p in bands)},
        "late_mean_return": {"value": late_mean, "required_min": float(crit["late_mean_return_min"]),
                             "passed": bool(late_mean >= float(crit["late_mean_return_min"]))},
        "goal_region": {"value": share, "reward_min": reward_min,
                        "required_min": float(crit["goal_region"]["min_share_of_recorded_steps"]),
                        "passed": bool(share >= float(crit["goal_region"]["min_share_of_recorded_steps"]))},
    }
    ok = all(c["passed"] for c in checks.values())
    out = {"checks": checks, "mean_return_by_phase": {ph: float(returns[[e["id"] for e in episodes if e["phase"] == ph]].mean())
                                                      for ph in PHASES if counts[ph]},
           "reasons": [name for name, c in checks.items() if not c["passed"]]}
    out["status"] = "smoke_not_judged" if smoke else ("accepted" if ok else "not_accepted")
    return out


def stage_manifest(cfg: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    from PIL import Image

    from .dmc_env import DmcEnv, goal_state, render_goal

    p = paths(cfg)
    episodes, bands = episode_plan(cfg, load_snapshots(cfg))
    kwargs = env_kwargs(cfg)
    T = kwargs["episode_env_steps"] // kwargs["action_repeat"]
    missing = [e["id"] for e in episodes if not _episode_done(p["frames"], p["work"], e["id"], T + 1)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} episodes are not collected yet (first: {missing[:5]}); run the collect stage")
    stacks: Dict[str, List[np.ndarray]] = {k: [] for k in ("actions", "qpos", "qvel", "reward_sum", "reward_last")}
    for e in episodes:
        with np.load(p["work"] / f"ep_{e['id']:06d}.npz") as z:
            for k in stacks:
                stacks[k].append(z[k])
    arrays = {k: np.stack(v) for k, v in stacks.items()}
    returns = arrays["reward_sum"].sum(axis=1).astype(np.float64)
    split = stratified_split(episodes, float(cfg["collect"]["split"]["val_fraction"]), int(cfg["collect"]["split"]["seed"]))
    p["meta"].mkdir(parents=True, exist_ok=True)
    arrays["split_is_val"] = np.asarray([split[e["id"]] == "val" for e in episodes])
    arrays["phase_index"] = np.asarray([PHASES.index(e["phase"]) for e in episodes], np.int8)
    for name, arr in arrays.items():
        np.save(p["meta"] / f"{name}.npy", arr)  # np.save is deterministic (no timestamps)
    env = DmcEnv(seed=0, **kwargs)
    info = goal_state(cfg["env"]["domain"], env)
    img = render_goal(env, info)
    Image.fromarray(img).save(p["dataset"] / "goal.png", optimize=False)
    write_json_atomic(p["dataset"] / "goal_state.json", info)

    files: Dict[str, str] = {}
    for path in sorted(p["dataset"].rglob("*")):
        rel = path.relative_to(p["dataset"]).as_posix()
        if path.is_file() and rel != "manifest.json" and ".tmp" not in rel:
            files[rel] = sha256_file(path)
    listed = {f"frames/ep_{e['id']:06d}.zfr" for e in episodes}
    extra = sorted(set(k for k in files if k.startswith("frames/")) - listed)
    if extra:
        raise RuntimeError(f"frames not in the episode plan: {extra[:5]}")
    total = hashlib.sha256("".join(f"{k} {files[k]}\n" for k in sorted(files)).encode()).hexdigest()
    acc = acceptance(cfg, episodes, returns, arrays["reward_last"], bands, smoke)
    manifest = {
        "format": MANIFEST_FORMAT, "name": cfg["name"].replace("_smoke", ""), "smoke": smoke,
        "env": cfg["env"], "layout": {"record_steps": T, "frames_per_episode": T + 1, "frames_dir": "frames",
                                     "frame_container": "lehami/frame_cache.py (zlib level 1 per frame, lossless)",
                                     "meta_dir": "meta", "meta_files": sorted(arrays),
                                     "action_range": [-1.0, 1.0], "qpos_dim": int(arrays["qpos"].shape[-1]),
                                     "action_dim": int(arrays["actions"].shape[-1])},
        "agent": {"seed": cfg["agent"]["seed"], "total_env_steps": cfg["agent"]["total_env_steps"],
                  "snapshots": [{k: s[k] for k in ("env_steps", "file", "eval_return")} for s in load_snapshots(cfg)]},
        "bands": jsonable_bands(bands),
        "collect": {"seed": cfg["collect"]["seed"], "phases": cfg["collect"]["phases"], "split": cfg["collect"]["split"]},
        "goal": {"image": "goal.png", "state_file": "goal_state.json", "state": info},
        "split": {"train": [e["id"] for e in episodes if split[e["id"]] == "train"],
                  "val": [e["id"] for e in episodes if split[e["id"]] == "val"]},
        "episodes": [dict({k: e[k] for k in ("id", "phase", "snapshot_env_steps", "noise_std", "reset_seed")},
                          split=split[e["id"]], num_frames=T + 1, **{"return": float(returns[e["id"]])})
                     for e in episodes],
        "files": files, "dataset_sha256": total, "acceptance": acc,
    }
    write_json_atomic(p["manifest"], manifest)
    return {"dataset_sha256": total, "manifest_file_sha256": sha256_file(p["manifest"]), "num_files": len(files),
            "acceptance_status": acc["status"], "acceptance_reasons": acc["reasons"],
            "mean_return_by_phase": acc["mean_return_by_phase"], "train_episodes": len(manifest["split"]["train"]),
            "val_episodes": len(manifest["split"]["val"])}


def verify_dataset(dataset_dir: Path, deep: bool = True) -> Dict[str, Any]:
    """Re-hashes every file of a dataset directory against its manifest. ``deep`` also decodes every frame container."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    bad, missing = [], []
    for rel, sha in manifest["files"].items():
        f = dataset_dir / rel
        if not f.is_file():
            missing.append(rel)
        elif sha256_file(f) != sha:
            bad.append(rel)
    total = hashlib.sha256("".join(f"{k} {manifest['files'][k]}\n" for k in sorted(manifest["files"])).encode()).hexdigest()
    out = {"files": len(manifest["files"]), "missing": missing, "mismatch": bad,
           "dataset_sha256_matches": total == manifest["dataset_sha256"], "dataset_sha256": manifest["dataset_sha256"]}
    if deep:
        from . import frame_cache as fc

        T = manifest["layout"]["frames_per_episode"]
        out["bad_containers"] = [e["id"] for e in manifest["episodes"]
                                 if fc._episode_done(fc.ep_file(dataset_dir / "frames", e["id"]), T) is None]
    out["ok"] = not (missing or bad or not out["dataset_sha256_matches"] or out.get("bad_containers"))
    return out


def stage_check(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = paths(cfg)
    ver = verify_dataset(p["dataset"])
    manifest = json.loads(p["manifest"].read_text())
    return {"verification": ver, "acceptance": manifest["acceptance"], "dataset_sha256": manifest["dataset_sha256"],
            "manifest_file_sha256": sha256_file(p["manifest"])}


STAGE_FUNCTIONS = {"train_agent": stage_train_agent, "collect": stage_collect, "manifest": stage_manifest, "check": stage_check}


# ---------------------------------------------------------------------------------------------- runner


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gpu", type=int, default=None, help="sets CUDA_VISIBLE_DEVICES (rendering with EGL on that GPU)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    ap.add_argument("--force", action="store_true", help="redo the selected stages")
    ap.add_argument("--no_upload", action="store_true")
    ap.add_argument("--fetch-deps", action="store_true", help="nothing to fetch: this experiment has no dependency")
    ap.add_argument("--workers", type=int, default=None, help="collection processes (default: CPU quota, at most 8)")
    ap.add_argument("--probe-backends", action="store_true", help="--check also renders one frame with every backend")
    return ap.parse_args(argv)


def check(cfg: Dict[str, Any], args) -> int:
    import importlib.util

    from .dmc_env import ensure_backend, probe_backend
    from .experiment import check_upload

    problems: List[str] = []
    missing = [m for m in ("dm_control", "mujoco", "torch", "PIL", "yaml") if importlib.util.find_spec(m) is None]
    if missing:
        problems.append(f"packages not importable: {', '.join(missing)} (pip install dm_control; mujoco comes with it)")
    backend = ensure_backend((cfg.get("render") or {}).get("backend"))
    probes = [probe_backend(b) for b in (("egl", "osmesa", "glfw") if args.probe_backends else (backend,))] if not missing else []
    for pr in probes:
        log(f"render backend {pr['backend']}: {'ok' if pr['ok'] else 'FAILED ' + str(pr['error'])} ({pr['seconds']:.1f} s)")
    if probes and not any(pr["ok"] for pr in probes if pr["backend"] == backend):
        problems.append(f"rendering with MUJOCO_GL={backend} does not work here (try --probe-backends; egl needs libEGL and "
                        f"a Mesa or NVIDIA ICD, osmesa needs libosmesa6)")
    out = paths(cfg)["out"]
    try:
        probe = out
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        log(f"output {out}: {free / 2 ** 30:.1f} GiB free on {probe}")
        if not os.access(probe, os.W_OK):
            problems.append(f"output directory not writable: {probe}")
    except OSError as error:
        problems.append(f"output directory not usable: {error}")
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    problems += check_upload(drive)
    for pr in problems:
        log(f"PROBLEM {pr}")
    log(f"check: {'problems found' if problems else 'ok'}; approved={cfg.get('approved')}; MUJOCO_GL={os.environ.get('MUJOCO_GL')}; "
        f"upload to {drive.get('remote')}")
    return 1 if problems else 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .dmc_env import ensure_backend
    from .experiment import load_config, provenance, upload

    config_path = Path(args.config).resolve()
    cfg, _ = load_config(config_path, args.smoke)
    ensure_backend((cfg.get("render") or {}).get("backend"))
    if args.fetch_deps:
        log("no dependency files: nothing to fetch")
        return 0
    if args.check:
        return check(cfg, args)
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2
    if check(cfg, args) == 1:
        return 1
    p = paths(cfg)
    p["out"].mkdir(parents=True, exist_ok=True)
    import yaml

    (p["out"] / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    stages = [s for s in STAGES if s in (args.stages or cfg["stages"])]
    prov = provenance(cfg, config_path, args.smoke)
    errors: Dict[str, Any] = {}
    timings: Dict[str, float] = {}
    t_start = time.time()
    for stage in stages:
        stage_file = p["stages"] / f"{stage}.json"
        if args.force and stage_file.is_file():
            stage_file.unlink()
            if stage == "collect":
                shutil.rmtree(p["frames"], ignore_errors=True)
                shutil.rmtree(p["work"], ignore_errors=True)
            if stage == "train_agent":
                shutil.rmtree(p["agent"], ignore_errors=True)
        if stage_file.is_file():
            log(f"{stage}: already done, skipped")
            continue
        if stage != "train_agent" and any(s in errors for s in STAGES[:STAGES.index(stage)]):
            errors[stage] = {"error": "not run: an earlier stage failed"}
            continue
        log(f"{stage}: started")
        t0 = time.time()
        try:
            if stage == "collect":
                result = stage_collect(cfg, args.workers)
            elif stage == "manifest":
                result = stage_manifest(cfg, args.smoke)
            else:
                result = STAGE_FUNCTIONS[stage](cfg)
        except Exception as error:  # noqa: BLE001 - recorded, the run goes on to report
            import traceback

            errors[stage] = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-3000:]}
            log(f"{stage}: FAILED {errors[stage]['error']}")
            continue
        result.update(stage_seconds=time.time() - t0, finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
        timings[stage] = result["stage_seconds"]
        write_json_atomic(stage_file, result)
        log(f"{stage}: done in {timings[stage]:.0f} s")
    results = {"name": cfg["name"], "seeds": cfg["seeds"], "approved": cfg.get("approved"), "provenance": prov,
               "stages": {s: json.loads((p["stages"] / f"{s}.json").read_text()) for s in STAGES
                          if (p["stages"] / f"{s}.json").is_file()},
               "failed_stages": errors, "timings_seconds": timings, "wall_seconds": time.time() - t_start}
    if (p["stages"] / "check.json").is_file():
        chk = results["stages"]["check"]
        results["dataset_sha256"] = chk["dataset_sha256"]
        results["manifest_file_sha256"] = chk["manifest_file_sha256"]
        results["acceptance"] = chk["acceptance"]
    prov["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    if results["stages"] or errors:
        write_json_atomic(p["out"] / ("results_smoke.json" if args.smoke else "results.json"), results)
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    failed = list(errors)
    if drive.get("remote") and results["stages"]:
        status = upload(p["out"], drive, cfg["name"])
        write_json_atomic(p["out"] / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
        if not status["ok"]:
            failed.append("upload")
    if failed:
        log(f"FAILED: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
