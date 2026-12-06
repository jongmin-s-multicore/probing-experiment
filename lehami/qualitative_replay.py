"""Post-hoc qualitative replay (user request 2026-12-06). Read-only on every result; never plans, never trains.

    python -m lehami.qualitative_replay --experiment experiments/033_s1_cartpole_upgrade1 [--max-episodes 3] [--out DIR] [--list]

What it does: for each plan unit of the DEFAULT arm it finds in the experiment's ``output_dir`` it replays STORED executed
actions in the simulator (DMC env as ``lehami.dmc_runner.make_env`` builds it; Push-T env as thread0 builds it) and writes
under ``<output_dir>/qualitative/`` (or ``--out``): per episode ``<group>/ep<id>_<success|fail>.gif`` and ``.png`` (a grid:
the goal image first, then the start, every 5th action, and the end), and ``qualitative.json``. No existing file is
opened for writing. The replay is a CHECK of what the unit json recorded, not a result: ``qualitative.json`` stores the
recorded and the replayed success / return and a ``differs`` flag.

Subset rule (fixed, in ``select_episodes``): per unit file, in the episode order of the unit json, the first
``--max-episodes`` (default 3) episodes that the unit json records as successful and the first N recorded as failed.
"Successful" = Push-T ``episodes.success`` / DMC ``episodes[i].reach`` (reach >= 0.5). Default arm only: a unit file is a
candidate when its file name contains ``default`` or it is ``plan.json`` / ``random.json`` (024's single plan unit,
the random control).

Where do the actions come from (survey, see README_qualitative.md in this folder's report): NO runner stores executed
actions today. Two sources exist:
  1. a sidecar ``<unit stem>.actions.npz`` next to the unit json (keys ``episode_ids`` (N,), ``actions`` (N, T, A) in
     simulator units, optional ``action_len`` (N,) = number of actions after which success was judged). No runner writes
     it yet; the replay reads it if it appears.
  2. DMC ``random.json`` (the random control): the actions are a deterministic function of (plan_seed, init_seed)
     (``dmc_mpc.run_random_episode``), regenerated here with the same RandomState call.
A candidate unit with neither source is listed under ``needs_replanning`` with a cost estimate from its timing fields and
is skipped (nothing is re-planned).

Frames: DMC ``env.render()`` (224 x 224, MUJOCO_GL=egl on the pod); Push-T the env's ``obs["visual"]`` from thread0's
``env.rollout`` (pygame / pymunk). The goal image: DMC the experiment's goal.png; Push-T ``obs_g["visual"]`` of the pair file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RULE = ("per unit file: first N episodes recorded successful and first N recorded failed, by episode index in the unit json; "
        "default arm only (file name contains 'default', starts with plan_eval_, or is plan.json / random.json)")
RETURN_TOL = 1e-3          # |replayed return - recorded return| above this counts as 'differs' (DMC)
STRIP_EVERY = 5            # grid: start, every 5th action, end
GRID_COLS = 12
TILE = 96                  # tile edge in the PNG grid (px)
GIF_FPS = 10


# ------------------------------------------------------------------------------------------------ selection


def select_episodes(success: Sequence[bool], n: int) -> List[Tuple[int, str]]:
    """``[(episode index, 'success' | 'fail'), ...]``: the first ``n`` successes then the first ``n`` failures, each by index."""
    succ = [i for i, s in enumerate(success) if bool(s)][:n]
    fail = [i for i, s in enumerate(success) if not bool(s)][:n]
    return [(i, "success") for i in succ] + [(i, "fail") for i in fail]


def grid_indices(n_frames: int, every: int = STRIP_EVERY) -> List[int]:
    """Frame indices of the PNG grid: 0, every, 2 * every, ... and the last frame (frame t = state after t actions)."""
    idx = list(range(0, n_frames, every))
    if idx[-1] != n_frames - 1:
        idx.append(n_frames - 1)
    return idx


# ------------------------------------------------------------------------------------------------ images


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(np.asarray(img, dtype=np.uint8)).resize((size, size), Image.BILINEAR))


def write_gif(frames: Sequence[np.ndarray], path: Path, fps: int = GIF_FPS) -> None:
    from PIL import Image

    ims = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)


def write_grid(frames: Sequence[np.ndarray], goal: np.ndarray, path: Path, every: int = STRIP_EVERY,
               cols: int = GRID_COLS, tile: int = TILE) -> List[int]:
    """PNG: tile 0 = the goal image (red frame), then the frames at ``grid_indices``. Returns the frame indices used."""
    from PIL import Image, ImageDraw

    idx = grid_indices(len(frames), every)
    tiles = [_resize(goal, tile)] + [_resize(frames[i], tile) for i in idx]
    cols = min(cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile, cols * tile, 3), 255, dtype=np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        canvas[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t
    im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(im)
    for k in range(len(tiles)):
        r, c = divmod(k, cols)
        label = "goal" if k == 0 else f"a{idx[k - 1]}"
        draw.text((c * tile + 3, r * tile + 2), label, fill=(255, 0, 0))
    draw.rectangle((0, 0, tile - 1, tile - 1), outline=(255, 0, 0))
    im.save(path)
    return idx


# ------------------------------------------------------------------------------------------------ replayers
# A replayer's ``replay(episode_id, actions, extra)`` returns {"frames": [frame_0 .. frame_T], "goal": img,
# "success": bool, "return": float | None}. frame_t = the state after t actions.


class DmcReplayer:
    kind = "dmc"

    def __init__(self, cfg: Dict[str, Any]):
        from . import dmc_runner as dr

        self.cfg = cfg
        self.manifest = dr.read_manifest(cfg)
        self.env = dr.make_env(cfg, self.manifest)
        self.goal = dr.load_goal(dr.paths(cfg)["goal"])
        self.last_env = int(cfg["metrics"]["hold"]["last_env_steps"])

    def replay(self, episode_id: int, actions: np.ndarray, extra: Dict[str, Any]) -> Dict[str, Any]:
        from .dmc_mpc import episode_metrics

        env = self.env
        env.reset(seed=int(episode_id))
        frames, rewards = [env.render()], []
        for a in actions:
            _, _, _, env_r, _ = env.step(a)
            rewards.extend(env_r)
            frames.append(env.render())
        m = episode_metrics(rewards, env.reward_min, self.last_env)
        return {"frames": frames, "goal": self.goal, "success": bool(m["reach"] >= 0.5), "return": float(m["return"])}


class PushTReplayer:
    kind = "pusht"

    def __init__(self, cfg: Dict[str, Any]):
        from .benchmarks import use_thread0

        use_thread0(REPO_ROOT / cfg["thread0_dir"])
        import gym

        spec = cfg["datasets"]["pusht"]
        self.env = gym.make(spec["env"]["name"], **spec["env"].get("kwargs", {}))
        self.frameskip = int(spec["frameskip"])
        self.seed = int(spec["plan"]["overrides"]["seed"])
        self._pairs: Dict[str, Any] = {}

    def _pair_file(self, path: str) -> Dict[str, Any]:
        import pickle

        if path not in self._pairs:
            p = Path(path)
            with open(p if p.is_absolute() else REPO_ROOT / p, "rb") as f:
                self._pairs[path] = pickle.load(f)
        return self._pairs[path]

    def replay(self, episode_id: int, actions: np.ndarray, extra: Dict[str, Any]) -> Dict[str, Any]:
        pairs = self._pair_file(extra["pairs_file"])
        i = int(episode_id)
        state_0, state_g = np.asarray(pairs["state_0"][i]), np.asarray(pairs["state_g"][i])
        obs, states = self.env.rollout(self.seed, state_0, np.asarray(actions))
        n = len(actions) if extra.get("action_len") is None else int(extra["action_len"])
        res = self.env.eval_state(state_g, states[min(n, len(states) - 1)])
        goal = np.asarray(pairs["obs_g"]["visual"][i])
        goal = goal[-1] if goal.ndim == 4 else goal
        return {"frames": [f for f in obs["visual"]], "goal": goal,
                "success": bool(res["success"]), "return": None}


def make_replayer(cfg: Dict[str, Any]):
    if (cfg.get("datasets") or {}).get("pusht") is not None:
        return PushTReplayer(cfg)
    if (cfg.get("data") or {}).get("manifest") and cfg.get("plan"):
        return DmcReplayer(cfg)
    raise ValueError("cannot tell the simulator of this experiment (no datasets.pusht, no data.manifest + plan)")


# ------------------------------------------------------------------------------------------------ discovery


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def is_candidate(path: Path) -> bool:
    n = path.name
    if n.startswith(("efficiency", "plan_search", "plan_ratio", "plan_wallclock")):
        return False
    return "default" in n or n.startswith("plan_eval_") or n in ("plan.json", "random.json")


def unit_episodes(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalise a unit json: ``{"kind", "ids", "success", "ret"(DMC), "seconds"(per episode, estimate input)}`` or None."""
    eps = data.get("episodes")
    if isinstance(eps, list) and eps and isinstance(eps[0], dict) and "init_seed" in eps[0]:      # DMC
        return {"kind": "dmc", "ids": [int(e["init_seed"]) for e in eps], "success": [float(e["reach"]) >= 0.5 for e in eps],
                "ret": [float(e["return"]) for e in eps],
                "seconds": [float(e["plan_seconds_total"]) if "plan_seconds_total" in e else None for e in eps]}
    if isinstance(eps, dict) and "success" in eps:                                                 # Push-T
        ms = eps.get("planning_amortized_ms")
        return {"kind": "pusht", "ids": list(range(len(eps["success"]))), "success": [bool(s) for s in eps["success"]],
                "ret": [None] * len(eps["success"]),
                "seconds": [m / 1000.0 for m in ms] if ms else [None] * len(eps["success"])}
    return None


def find_units(out_dir: Path) -> List[Path]:
    q = out_dir / "qualitative"
    return sorted(p for p in out_dir.rglob("*.json") if q not in p.parents and is_candidate(p))


def random_actions(plan_seed: int, init_seed: int, steps: int, action_dim: int) -> np.ndarray:
    """The actions of ``dmc_mpc.run_random_episode`` (same RandomState, same draw order)."""
    rng = np.random.RandomState(int(plan_seed) * 1_000_003 + int(init_seed))
    return np.stack([rng.uniform(-1.0, 1.0, size=action_dim) for _ in range(int(steps))])


def actions_source(unit: Path, data: Dict[str, Any], info: Dict[str, Any], side: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The stored-action source of a unit, or None. ``fn(index in the unit json, action_dim) -> (actions, extra)``.
    ``side`` overrides the sidecar path (the re-plan puts its sidecar under qualitative/)."""
    side = side or unit.with_name(unit.stem + ".actions.npz")
    if side.is_file():
        z = np.load(side)
        pos = {int(e): k for k, e in enumerate(z["episode_ids"])}
        lens = z["action_len"] if "action_len" in z.files else None

        def fn(j: int, action_dim: int, _z=z, _pos=pos, _lens=lens):
            k = _pos[info["ids"][j]]
            return np.asarray(_z["actions"][k]), {"pairs_file": data.get("pairs_file"),
                                                  "action_len": None if _lens is None else int(_lens[k])}
        return {"source": f"sidecar {side.name}", "fn": fn, "have": set(pos)}
    if unit.name == "random.json" and info["kind"] == "dmc" and "plan_seed" in data:
        def fn(j: int, action_dim: int, _d=data):
            return random_actions(_d["plan_seed"], info["ids"][j], _d["record_steps"], action_dim), {}
        return {"source": "random control regenerated from (plan_seed, init_seed)", "fn": fn, "have": set(info["ids"])}
    return None


# ------------------------------------------------------------------------------------------------ main


def replan_estimate(info: Dict[str, Any], picks: List[Tuple[int, str]]) -> Dict[str, Any]:
    sec = info["seconds"]
    known = [s for s in sec if s is not None]
    sub = [sec[i] for i, _ in picks if sec[i] is not None]
    return {"unit_gpu_minutes_all_episodes": round(sum(known) / 60.0, 2) if known else None,
            "subset_gpu_minutes": round(sum(sub) / 60.0, 2) if sub else None,
            "per_episode_seconds_mean": round(float(np.mean(known)), 2) if known else None,
            "note": "estimate from the unit json's timing fields (Push-T: planning_amortized_ms = batch time / batch size, so "
                    "re-planning single episodes may cost more per episode; DMC: plan_seconds_total per episode), model "
                    "load / simulator not included"}


def render_unit(replayer, qdir: Path, rel: str, info: Dict[str, Any], picks: List[Tuple[int, str]], src: Dict[str, Any],
                report: Dict[str, Any], replanned: Optional[Dict[int, Dict[str, Any]]] = None,
                actions_origin: Optional[str] = None) -> None:
    """Replays the picked episodes of one unit and appends their records to ``report["episodes"]``.
    ``replanned``: {episode id: {"success", "return"}} of a qualitative re-plan, recorded next to the original numbers."""
    group = qdir / rel.replace("/", "_").removesuffix(".json")
    group.mkdir(parents=True, exist_ok=True)
    for j, outcome in picks:
        eid = info["ids"][j]
        actions, extra = src["fn"](j, int(replayer.env.action_dim))
        r = replayer.replay(eid, actions, extra)
        stem = f"ep{eid:04d}_{outcome}"
        write_gif(r["frames"], group / f"{stem}.gif")
        idx = write_grid(r["frames"], r["goal"], group / f"{stem}.png")
        ret_diff = None if (r["return"] is None or info["ret"][j] is None) else abs(r["return"] - info["ret"][j])
        differs = bool(r["success"] != info["success"][j] or (ret_diff is not None and ret_diff > RETURN_TOL))
        rec = {
            "unit": rel, "episode_id": eid, "index_in_unit": j, "outcome_recorded": outcome,
            "actions_source": actions_origin or src["source"],
            "n_actions": int(len(actions)), "gif": str((group / f"{stem}.gif").relative_to(qdir)),
            "png": str((group / f"{stem}.png").relative_to(qdir)), "grid_frame_indices": idx,
            "recorded": {"success": info["success"][j], "return": info["ret"][j]},
            "replayed": {"success": r["success"], "return": r["return"]}, "return_abs_diff": ret_diff, "differs": differs}
        if replanned is not None:
            rp = replanned.get(eid)
            rec["replanned"] = rp
            if rp is not None:
                rrd = None if (rp.get("return") is None or info["ret"][j] is None) else abs(rp["return"] - info["ret"][j])
                rec["replanned_differs_from_recorded"] = bool(rp["success"] != info["success"][j] or (rrd is not None and rrd > RETURN_TOL))
        report["episodes"].append(rec)


def run(experiment: Path, n: int, out: Optional[Path], list_only: bool = False,
        replayer_factory: Callable[[Dict[str, Any]], Any] = make_replayer) -> Dict[str, Any]:
    import yaml

    experiment = Path(experiment)
    cfg = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    qdir = Path(out) if out else out_dir / "qualitative"
    report: Dict[str, Any] = {"experiment": experiment.name, "rule": RULE, "max_per_outcome": n, "output_dir": str(out_dir),
                              "return_tolerance": RETURN_TOL, "grid": f"goal + frame 0, every {STRIP_EVERY}th action, last",
                              "episodes": [], "needs_replanning": [], "no_episode_records": []}
    replayer = None
    for unit in find_units(out_dir):
        data = read_json(unit)
        info = unit_episodes(data) if data else None
        rel = str(unit.relative_to(out_dir))
        if info is None:
            report["no_episode_records"].append(rel)
            continue
        picks = select_episodes(info["success"], n)
        src = actions_source(unit, data, info)
        if src is None:
            report["needs_replanning"].append(dict(unit=rel, reason="no executed actions stored", subset=[info["ids"][i] for i, _ in picks],
                                                   **replan_estimate(info, picks)))
            continue
        if list_only:
            report["episodes"].append({"unit": rel, "source": src["source"], "subset": [info["ids"][i] for i, _ in picks]})
            continue
        if replayer is None:
            replayer = replayer_factory(cfg)
        render_unit(replayer, qdir, rel, info, picks, src, report)
    report["n_replayed"] = len(report["episodes"]) if not list_only else 0
    report["n_differs"] = sum(1 for e in report["episodes"] if e.get("differs"))
    report["n_units_needing_replanning"] = len(report["needs_replanning"])
    if not list_only:
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "qualitative.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", required=True, help="experiments/0XX_name")
    ap.add_argument("--max-episodes", type=int, default=3, help="N successful + N failed episodes per unit file (default 3)")
    ap.add_argument("--out", default=None, help="default <output_dir>/qualitative")
    ap.add_argument("--list", action="store_true", help="only list what is replayable / needs re-planning; render nothing, write nothing")
    ap.add_argument("--replan", action="store_true", help="re-run the default arm on the subset with action recording, then render (lehami.qualitative_replan)")
    ap.add_argument("--seed", type=int, default=0, help="training seed for --replan (default 0)")
    ap.add_argument("--force", action="store_true", help="--replan: run again even if qualitative/units/... exist")
    a = ap.parse_args(argv)
    if a.replan:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "4")  # modest CPU use next to other jobs; set before torch / numpy do heavy work
        from .qualitative_replan import replan

        rep = replan(Path(a.experiment), a.max_episodes, a.seed, Path(a.out) if a.out else None, a.list, a.force)
        print(json.dumps(rep, indent=2, default=str) if a.list else json.dumps(
            {k: rep.get(k) for k in ("experiment", "n_replayed", "n_differs", "n_replanned_differs")} | {"errors": len(rep["errors"])}))
        return 1 if rep["errors"] else 0
    rep = run(Path(a.experiment), a.max_episodes, Path(a.out) if a.out else None, a.list)
    print(json.dumps({k: rep[k] for k in ("experiment", "n_replayed", "n_differs", "n_units_needing_replanning")}))
    if a.list:
        print(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
