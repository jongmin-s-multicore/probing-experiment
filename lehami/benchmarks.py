"""Benchmarks the experiment runner can train and evaluate on.

``SyntheticBenchmark`` needs nothing but this package. ``Thread0Benchmark`` uses the DINO-WM code in
``thread0``: its dataset loaders, its frozen DINOv2 encoder, its simulators and its planning protocol.
It must run in that repository's Python environment (``source thread0/repro/env.sh``).
``SyntheticProprioBenchmark`` is for selftests only.

Both expose ``check``, ``train_loaders``, ``eval_loader``, ``build_model``, ``load_model``, ``plan`` and
``has_baseline``; ``Thread0Benchmark`` also has ``baseline``.

``proprio`` in the model settings is a switch of the runner, not a model argument: ``build_model`` turns it
into ``proprio_dim`` (the benchmark's proprio dimension when on, 0 when off or absent).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import pickle
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import SyntheticPhysicsDataset, collate_trajectories
from .eval_metrics import evaluate_mpc_suite, synchronize_planning_device
from .evaluate import load_model
from .models.lehami_world_model import LeHamiWorldModel
from .train import set_seed

THREAD0_MODULES = ("datasets", "models", "utils", "planning", "plan", "env", "preprocessor")
REPO_ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``base`` with ``override`` applied; nested dicts are merged, everything else replaced."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return value.tolist()
    return value


def expand_env(value: Any) -> Any:
    """Expands ``$VAR`` in the strings of a config value; an unset variable is an error."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "$" in expanded:
            raise KeyError(f"environment variable in {value!r} is not set (source thread0/repro/env.sh)")
        return expanded
    return value


@contextmanager
def working_dir(path: Path):
    """thread0's planning code writes its logs and plots to the current directory."""
    path.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_count(path) -> int:
    """Number of start/goal pairs in a pair file (thread0's ``plan_targets.pkl`` layout)."""
    with open(path, "rb") as handle:
        return len(np.asarray(pickle.load(handle)["state_0"]))


def fixed_pairs_file(plan_spec: Dict[str, Any]) -> Optional[Path]:
    """``plan.pairs_file`` of a benchmark spec (relative to the repository root), or None when it is not set."""
    name = (plan_spec or {}).get("pairs_file")
    return REPO_ROOT / name if name else None


class SyntheticBenchmark:
    """``SyntheticPhysicsDataset``: features without an encoder, and its own simulator for planning.

    Planning is open-loop CEM (``eval_metrics.evaluate_mpc_suite``) whose plans are executed in the
    simulator; there is no re-planning.
    """

    eval_split = "test"
    has_baseline = False

    def __init__(self, spec: Dict[str, Any], seed: int):
        self.spec = spec
        self.seed = seed

    def _dataset(self, split: str, seq_len: int) -> SyntheticPhysicsDataset:
        return SyntheticPhysicsDataset(
            split=split,
            seq_len=seq_len,
            seed=self.seed,
            num_trajectories=self.spec["num_trajectories"][split],
            **self.spec.get("dataset", {}),
        )

    def check(self, stages) -> List[str]:
        return []

    def train_loaders(self, seq_len: int, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
        train, val = self._dataset("train", seq_len), self._dataset("val", seq_len)
        kwargs = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate_trajectories)
        return (
            DataLoader(train, shuffle=True, drop_last=len(train) > batch_size, **kwargs),
            DataLoader(val, shuffle=False, **kwargs),
        )

    def eval_loader(self, seq_len: int, batch_size: int, num_workers: int) -> DataLoader:
        return DataLoader(
            self._dataset("test", seq_len), batch_size=batch_size, num_workers=num_workers,
            collate_fn=collate_trajectories,
        )

    def build_model(self, model_cfg: Dict[str, Any]) -> LeHamiWorldModel:
        model_cfg = dict(model_cfg)
        if model_cfg.pop("proprio", False):
            raise ValueError("the synthetic benchmark has no proprio: set model.proprio to false")
        data = self._dataset("train", 2)
        return LeHamiWorldModel(
            enc_dim=data.enc_dim, num_patches=data.num_patches, action_dim=data.action_dim, **model_cfg
        )

    def load_model(self, checkpoint: Path, device: torch.device) -> LeHamiWorldModel:
        return load_model(checkpoint, device)[0]

    def plan(self, model: LeHamiWorldModel, out_dir: Path, device: torch.device, pairs_file: Path) -> Dict[str, Any]:
        """``pairs_file`` is not used: the start/goal pairs are the test trajectories of this seed."""
        cfg = dict(self.spec.get("plan", {}))
        horizon = cfg.pop("horizon")
        dataset = self._dataset("test", model.history + horizon)
        loader = DataLoader(dataset, batch_size=cfg.pop("batch_size", 32), collate_fn=collate_trajectories)

        def env_fn(batch, t0, actions):
            return dataset.simulate(batch["pos"][:, t0], batch["vel"][:, t0], batch["anchors"], actions)

        episode_times: List[float] = []
        metrics = evaluate_mpc_suite(
            model, loader, horizon=horizon, env_fn=env_fn, device=device,
            generator=torch.Generator().manual_seed(self.seed), episode_planning_ms=episode_times, **cfg,
        )
        return {
            "protocol": dict(self.spec.get("plan", {}), planner="open-loop CEM, executed once"),
            "metrics": metrics,
            "episodes": {"planning_amortized_ms": episode_times},
            "planning_timing": {
                "definition": "synchronized planner call wall time divided by call batch size; not episode latency",
                "scope": "cem_mpc_plan only; excludes encoding, evaluation and simulator",
            },
        }


class SyntheticProprioDataset(SyntheticPhysicsDataset):
    """Selftest only: ``SyntheticPhysicsDataset`` whose items also carry ``proprio`` ``(T, 4)``, the position and
    velocity of disc 0 (the disc the action pushes)."""

    proprio_dim = 4

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = super().__getitem__(idx)
        item["proprio"] = torch.cat([item["pos"][:, 0], item["vel"][:, 0]], dim=-1)
        return item


class SyntheticProprioBenchmark(SyntheticBenchmark):
    """Selftest only (``type: synthetic_proprio``): synthetic features with a proprio, a ``build_model`` that takes
    ``proprio: true``, and a fake ``plan`` that never touches thread0.

    ``plan`` handles the pair file like ``Thread0Benchmark.plan`` (``plan.pairs_file`` of the spec is read and never
    written; without it the runner's file is sampled once and reused) and returns ``episodes``, ``start``,
    ``protocol``, ``pairs`` and ``pairs_sha256``. The success list is made up: the first
    ``round(plan.success_rate * n_evals)`` pairs succeed (default rate 0.5). The model is not used.
    """

    def _dataset(self, split: str, seq_len: int) -> SyntheticPhysicsDataset:
        return SyntheticProprioDataset(
            split=split,
            seq_len=seq_len,
            seed=self.seed,
            num_trajectories=self.spec["num_trajectories"][split],
            **self.spec.get("dataset", {}),
        )

    def check(self, stages) -> List[str]:
        fixed = fixed_pairs_file(self.spec.get("plan"))
        if fixed is not None and {"plan", "untrained"} & set(stages) and not fixed.is_file():
            return [f"WAITING: start/goal pair file not found: {fixed} (plan.pairs_file; pairs are never sampled here; train and evaluate do not need it, the planning stages wait, exit code 2)"]
        return []

    def build_model(self, model_cfg: Dict[str, Any]) -> LeHamiWorldModel:
        model_cfg = dict(model_cfg)
        use_proprio = bool(model_cfg.pop("proprio", False))
        data = self._dataset("train", 2)
        return LeHamiWorldModel(
            enc_dim=data.enc_dim, num_patches=data.num_patches, action_dim=data.action_dim,
            proprio_dim=data.proprio_dim if use_proprio else 0, **model_cfg,
        )

    def plan(self, model: LeHamiWorldModel, out_dir: Path, device: torch.device, pairs_file: Path) -> Dict[str, Any]:
        spec = self.spec["plan"]
        n, seed = int(spec["overrides"]["n_evals"]), int(spec["overrides"]["seed"])
        fixed = fixed_pairs_file(spec)
        if fixed is not None:
            if not fixed.is_file():
                raise FileNotFoundError(f"start/goal pair file not found: {fixed} (pairs are never sampled here)")
            pairs_file = fixed
        out_dir.mkdir(parents=True, exist_ok=True)
        reuse = pairs_file.is_file()
        if reuse:
            if pair_count(pairs_file) != n:
                raise ValueError(f"{pairs_file} has {pair_count(pairs_file)} pairs but the config plans {n}")
        else:
            rng = np.random.RandomState(seed)
            pairs_file.parent.mkdir(parents=True, exist_ok=True)
            with open(pairs_file, "wb") as handle:
                pickle.dump({"state_0": rng.randint(0, 6, size=(n, 2)).astype(float),
                             "state_g": rng.randint(0, 6, size=(n, 2)).astype(float)}, handle)
        hits = int(round(float(spec.get("success_rate", 0.5)) * n))
        episodes = {"success": [1.0] * hits + [0.0] * (n - hits)}
        start = {"success": [0.0] * n}
        protocol = deep_merge(dict(spec.get("overrides") or {}), spec.get("lehami_overrides") or {})
        result = {
            "metrics": mean_metrics(episodes), "episodes": episodes,
            "start": {"metrics": mean_metrics(start), "episodes": start},
            "protocol": dict(protocol, planner="stub (selftest)"), "pairs": "reused" if reuse else "sampled",
            "pairs_sha256": file_sha256(pairs_file),
        }
        if fixed is not None:
            result["pairs_file"] = str(spec["pairs_file"])
        return result


def use_thread0(thread0_dir: Path) -> None:
    """Puts thread0 first on ``sys.path`` and refuses modules of the same names loaded from elsewhere."""
    root = Path(thread0_dir).resolve()
    if not (root / "plan.py").is_file():
        raise FileNotFoundError(f"{root} is not the thread0 (DINO-WM) repository")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for name in THREAD0_MODULES:
        origin = getattr(sys.modules.get(name), "__file__", None)
        if origin and root not in Path(origin).resolve().parents:
            raise ImportError(f"module {name!r} is already imported from {origin}, not from {root}")


class FrozenDinoEncoder(nn.Module):
    """thread0's DINOv2 patch encoder with the input resize DINO-WM applies before it.

    Frames ``(B, 3, image_size, image_size)`` -> patch tokens ``(B, (image_size // 16) ** 2, emb_dim)``.
    """

    def __init__(self, name: str = "dinov2_vits14", image_size: int = 224):
        super().__init__()
        from models.dino import DinoV2Encoder
        from torchvision import transforms

        self.base = DinoV2Encoder(name, "x_norm_patchtokens")
        side = image_size // 16
        self.resize = transforms.Resize(side * self.base.patch_size)
        self.emb_dim = self.base.emb_dim
        self.num_patches = side * side

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.base(self.resize(frames))


class PlanningAdapter(nn.Module):
    """``LeHamiWorldModel`` behind the interface thread0's planners and evaluator use.

    ``visual`` carries ``Z_V`` and ``proprio`` carries ``Z_K``, so ``alpha`` of thread0's planning
    objective is the weight of the momentum tokens. A model without proprio does not use the robot's
    proprioception; a model with it (``proprio_dim > 0``) extracts every state with ``obs["proprio"]``
    (normalised by thread0's preprocessor), so both streams then end with their proprio token.

    The state of frame ``j`` is extracted from the frames up to ``j`` that the planner provides.
    thread0 always provides a single frame, so every plan starts from, and aims at, a ``Z_K`` without
    motion information; train with ``static_init_prob > 0`` for this.
    """

    decoder = None

    def __init__(self, model: LeHamiWorldModel):
        super().__init__()
        self.model = model.eval()

    def _proprio(self, obs: Dict[str, torch.Tensor], visual: torch.Tensor) -> Optional[torch.Tensor]:
        """``obs["proprio"]`` as float32 on the device of the frames (thread0's preprocessor may hand it over as
        float64), or None for a model without proprio."""
        dim = self.model.proprio_dim
        if dim == 0:
            return None
        if obs.get("proprio") is None:
            raise ValueError(f"the model uses proprio (proprio_dim={dim}) but the observation has none")
        proprio = torch.as_tensor(obs["proprio"]).to(device=visual.device, dtype=torch.float32)
        if proprio.dim() != 3 or proprio.shape[-1] != dim or tuple(proprio.shape[:2]) != tuple(visual.shape[:2]):
            raise ValueError(
                f"expected proprio (B, T, {dim}) for frames {tuple(visual.shape[:2])}, got {tuple(proprio.shape)}"
            )
        return proprio

    def _states(self, visual: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.model.encode_features(visual)
        history = self.model.history
        states = []
        for j in range(feats.shape[1]):
            lo = max(0, j - history + 1)
            states.append(
                self.model.token_extractor(feats[:, lo : j + 1], None if proprio is None else proprio[:, lo : j + 1])
            )
        return torch.stack([s[0] for s in states], dim=1), torch.stack([s[1] for s in states], dim=1)

    @torch.no_grad()
    def encode_obs(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        z_k, z_v = self._states(obs["visual"], self._proprio(obs, obs["visual"]))
        return {"visual": z_v, "proprio": z_k}

    @torch.no_grad()
    def rollout(self, obs_0: Dict[str, torch.Tensor], act: torch.Tensor):
        """``obs_0`` with ``n`` frames and ``act`` ``(B, T, A)`` -> states of the ``n`` frames and of the
        ``T - n + 1`` steps after them, as in ``VWorldModel.rollout`` (``act[:, n - 1]`` is the first
        action applied)."""
        visual = obs_0["visual"]
        proprio = self._proprio(obs_0, visual)
        # CEM passes the same start observation once per sampled action sequence: encode it once.
        shared = visual.shape[0] > 1 and bool((visual == visual[:1]).all())
        if shared and proprio is not None:
            shared = bool((proprio == proprio[:1]).all())
        if shared:
            z_k, z_v = self._states(visual[:1], None if proprio is None else proprio[:1])
            z_k = z_k.expand(visual.shape[0], *z_k.shape[1:])
            z_v = z_v.expand(visual.shape[0], *z_v.shape[1:])
        else:
            z_k, z_v = self._states(visual, proprio)
        k_seq, v_seq = self.model.rollout(z_k[:, -1], z_v[:, -1], act[:, z_k.shape[1] - 1 :].to(z_k.device))
        return {"visual": torch.cat([z_v, v_seq], dim=1), "proprio": torch.cat([z_k, k_seq], dim=1)}, None


def collate_slices(batch) -> Dict[str, torch.Tensor]:
    """thread0 slices ``(obs, act, state)`` -> ``{"obs": frames (B, T, 3, H, W), "actions": (B, T, A),
    "proprio": (B, T, D_p)}``. The proprio is always there; a model without proprio drops it."""
    return {
        "obs": torch.stack([item[0]["visual"] for item in batch]),
        "actions": torch.stack([item[1] for item in batch]),
        "proprio": torch.stack([item[0]["proprio"] for item in batch]).float(),
    }


def plan_protocol(thread0_dir: Path, spec: Dict[str, Any]) -> Dict[str, Any]:
    """thread0's planning config ``conf/<base>`` (+ ``conf/planner/<planner>.yaml``) with ``overrides``."""
    from omegaconf import OmegaConf

    conf = Path(thread0_dir) / "conf"
    cfg = OmegaConf.load(conf / spec["base"])
    for key in ("hydra", "defaults"):
        cfg.pop(key, None)
    if spec.get("planner"):
        cfg["planner"] = OmegaConf.load(conf / "planner" / f"{spec['planner']}.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.create(spec.get("overrides") or {}))
    return dict(OmegaConf.to_container(cfg, resolve=True), wandb_logging=False)


@contextmanager
def recorded_final_states():
    """Records thread0's evaluator and the simulator states its last evaluation was computed from."""
    from planning.evaluator import PlanEvaluator

    record: Dict[str, Any] = {}
    original = PlanEvaluator._compute_rollout_metrics

    def recording(self, e_state, e_obs, i_z_obs):
        record.update(evaluator=self, e_state=e_state)
        return original(self, e_state=e_state, e_obs=e_obs, i_z_obs=i_z_obs)

    PlanEvaluator._compute_rollout_metrics = recording
    try:
        yield record
    finally:
        PlanEvaluator._compute_rollout_metrics = original


def episode_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    """The environment's goal test per start/goal pair, for the states of the last evaluation."""
    evaluator = record["evaluator"]
    return evaluator.env.eval_state(evaluator.state_g, record["e_state"])


def mean_metrics(episodes: Dict[str, Any]) -> Dict[str, float]:
    """Means over the pairs, named as in thread0's logs (``success_rate``, ``mean_<key>``)."""
    return {
        "success_rate" if key == "success" else f"mean_{key}": float(np.mean(np.asarray(value, dtype=float)))
        for key, value in episodes.items()
    }


@contextmanager
def recorded_planning_times(workspace_class):
    """Instrument the planner invoked by thread0, including planning_main's workspace.

    thread0 MPC calls its sub-planner with the *full*, fixed-order batch, including
    already-successful slots; the subsequent action mask does not skip planning.
    Record all those slots, not just unsuccessful episodes. The inner call includes
    its own preprocessing, logging and any evaluator/simulator calls it performs;
    MPC's outer evaluation, final evaluation and setup are excluded.

    This temporarily patches the workspace class and is intended for the runner's
    single-threaded, one-workspace-per-process execution.
    """
    record: Dict[str, Any] = {}
    original = workspace_class.perform_planning

    def performing(workspace, *args, **kwargs):
        if record:
            raise RuntimeError("planning timing expects one workspace per invocation")
        outer = workspace.planner
        target = getattr(outer, "sub_planner", outer)
        original_plan = target.plan
        had_instance_plan = "plan" in vars(target)
        instance_plan = vars(target).get("plan")
        n = len(workspace.state_0)
        totals = [0.0] * n
        calls = [0] * n
        completed_calls = [0] * n
        record.update(totals=totals, calls=calls, completed_calls=completed_calls)

        def timed(obs_0, obs_g, actions=None):
            size = obs_0["visual"].shape[0]
            if size != n or size == 0:
                raise ValueError("thread0 planning timing requires the full fixed-order episode batch")
            completed = getattr(outer, "is_success", None) if target is not outer else None
            completed = np.zeros(n, dtype=bool) if completed is None else np.asarray(completed, dtype=bool).copy()
            if completed.shape != (n,):
                raise ValueError("thread0 success mask does not match planning batch")
            synchronize_planning_device(target.device)
            start = time.perf_counter()
            result = original_plan(obs_0=obs_0, obs_g=obs_g, actions=actions)
            synchronize_planning_device(target.device)
            share = 1000.0 * (time.perf_counter() - start) / size
            for i in range(size):
                totals[i] += share
                calls[i] += 1
                completed_calls[i] += int(completed[i])
            return result

        target.plan = timed
        try:
            result = original(workspace, *args, **kwargs)
            if not any(calls):
                raise RuntimeError("thread0 performed no instrumented planner calls")
            return result
        finally:
            if had_instance_plan:
                target.plan = instance_plan
            else:
                del target.plan

    workspace_class.perform_planning = performing
    try:
        yield record
    finally:
        workspace_class.perform_planning = original


def add_planning_times(metrics: Dict[str, Any], episodes: Dict[str, Any], timing: Dict[str, Any]) -> Dict[str, Any]:
    """Add timing without changing existing environment metrics or their names."""
    totals = timing["totals"]
    if "success" in episodes and len(episodes["success"]) != len(totals):
        raise ValueError("planning timing and final episode counts differ")
    episodes["planning_amortized_ms"] = totals
    episodes["planning_call_count"] = timing["calls"]
    episodes["planning_completed_slot_call_count"] = timing["completed_calls"]
    metrics["mean_planning_amortized_ms"] = float(np.mean(totals))
    return {
        "definition": "sum over calls of synchronized planner call wall time / call batch size; not episode latency",
        "scope": "thread0 sub-planner call (or top-level planner if no sub-planner); includes its internal "
                 "preprocessing, logging and evaluator/simulator calls; excludes outer MPC and final evaluation",
        "slots": "all fixed-order batch slots participate, including already-successful slots; "
                 "planning_completed_slot_call_count counts calls after prior success",
        "clock": "perf_counter; synchronize planner CUDA device before and after each call",
    }


def run_planning(wm: nn.Module, trajectories, env_spec: Dict[str, Any], frameskip: int,
                 cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """thread0's ``PlanWorkspace`` (start/goal pairs, planner, simulator evaluation) with ``wm``.

    Returns ``metrics`` (thread0's final evaluation logs), ``episodes`` (the goal test per pair after
    planning) and ``start`` (the same test on the start states, i.e. the outcome of not acting, computed
    without the simulator). ``logs.json`` and ``plan_targets.pkl`` are written to ``out_dir``.
    """
    import gym
    import plan

    def make():
        return gym.make(env_spec["name"], **env_spec.get("kwargs", {}))

    if env_spec.get("vector", "subproc") == "serial":
        from env.serial_vector_env import SerialVectorEnv

        envs = SerialVectorEnv([make() for _ in range(cfg["n_evals"])])
    else:
        from env.venv import SubprocVectorEnv

        envs = SubprocVectorEnv([make for _ in range(cfg["n_evals"])])
    try:
        with working_dir(out_dir), recorded_final_states() as record, recorded_planning_times(plan.PlanWorkspace) as timing:
            plan.seed(cfg["seed"])
            workspace = plan.PlanWorkspace(
                cfg_dict=cfg, wm=wm, dset=trajectories, env=envs, env_name=env_spec["name"],
                frameskip=frameskip, wandb_run=None,
            )
            goal, start_state = np.asarray(workspace.state_g), np.asarray(workspace.state_0)
            if start_state.ndim != goal.ndim:  # deformable: flat particle states from the dataset
                start_state = start_state.reshape(len(start_state), -1, goal.shape[-1])
            start = envs.eval_state(goal, start_state)
            from . import action_record

            undo = action_record.wrap_pusht_planner(workspace, frameskip) if action_record.enabled() else None
            try:
                metrics = workspace.perform_planning()
            finally:
                if undo:
                    undo()
            episodes = episode_metrics(record)
            timing_info = add_planning_times(metrics, episodes, timing)
    finally:
        getattr(envs, "close", lambda: None)()
    return jsonable({
        "metrics": metrics,
        "episodes": episodes,
        "start": {"metrics": mean_metrics(start), "episodes": start},
        "planning_timing": timing_info,
    })


class Thread0Benchmark:
    """A DINO-WM benchmark: frames through thread0's loader, frozen DINOv2 features computed on the fly,
    and planning with thread0's planner and simulator.

    Planning follows thread0's protocol for the environment (``spec["plan"]``). The first planning run
    samples the start/goal pairs; every later run, and the DINO-WM baseline, reuses them. With
    ``plan.pairs_file`` in the spec (a path relative to the repository root) the pairs are read from that
    file only: it is never written, and a missing file is an error.
    """

    eval_split = "valid"

    def __init__(self, spec: Dict[str, Any], seed: int, thread0_dir: str):
        self.spec = spec
        self.seed = seed
        self.thread0 = Path(thread0_dir).resolve()
        self.action_dim = None
        self.proprio_dim = None

    @property
    def has_baseline(self) -> bool:
        return bool((self.spec.get("baseline") or {}).get("enabled"))

    def check(self, stages) -> List[str]:
        """Problems that would stop the given stages: missing packages, data or baseline checkpoint."""
        problems = []
        if not (self.thread0 / "plan.py").is_file():
            return [f"thread0 repository not found at {self.thread0}"]
        planning = bool({"plan", "untrained", "baseline"} & set(stages))
        modules = ["torchvision", "einops", "decord"]
        if planning:
            modules += ["hydra", "omegaconf", "gym"]
            if self.spec["env"]["name"] == "deformable_env":
                modules.append("pyflex")
        missing = [m for m in modules if importlib.util.find_spec(m) is None]
        if missing:
            problems.append(f"packages not importable: {', '.join(missing)} (source thread0/repro/env.sh)")
        if planning and not (self.thread0 / "conf" / self.spec["plan"]["base"]).is_file():
            problems.append(f"planning config conf/{self.spec['plan']['base']} not found in thread0")
        fixed = fixed_pairs_file(self.spec.get("plan"))
        if planning and fixed is not None and not fixed.is_file():
            problems.append(f"WAITING: start/goal pair file not found: {fixed} (plan.pairs_file; pairs are never sampled here; train and evaluate do not need it, the planning stages wait, exit code 2)")
        try:
            data_path = Path(expand_env(self.spec["loader_kwargs"]["data_path"]))
            if not data_path.exists():
                problems.append(f"data not found: {data_path}")
            else:
                from . import frame_cache

                need = ["train", "valid"] if "train" in stages else ["valid"]
                cache_problems = frame_cache.status(self.spec, need, deep=True)
                if frame_cache.settings(self.spec) and not frame_cache.settings(self.spec)["required"]:
                    cache_problems = []  # required: false falls back to decord (warned at run time)
                problems += cache_problems
            if "baseline" in stages and self.has_baseline:
                baseline = self.spec["baseline"]
                run = Path(expand_env(baseline["ckpt_base_path"])) / "outputs" / baseline["model_name"]
                files = [run / "hydra.yaml", run / "checkpoints" / f"model_{baseline.get('model_epoch', 'latest')}.pth"]
                problems += [f"DINO-WM baseline file not found: {f}" for f in files if not f.is_file()]
        except KeyError as error:
            problems.append(str(error.args[0]))
        return problems

    def _load(self, seq_len: int, need=("train", "valid")):
        """thread0's ``(slices, trajectories)``, each with ``"train"`` and ``"valid"``.

        With ``frame_cache`` in the spec the splits in ``need`` read their frames from the decoded-frame cache
        (``lehami/frame_cache.py``); required and missing / incomplete is an error, there is no fallback."""
        use_thread0(self.thread0)
        from datasets.img_transforms import default_transform

        module, _, attr = self.spec["loader"].rpartition(".")
        loader = getattr(importlib.import_module(module), attr)
        set_seed(self.seed)  # thread0 orders its slices with the global numpy generator
        slices, trajectories = loader(
            transform=default_transform(self.spec.get("image_size", 224)),
            num_hist=seq_len,
            num_pred=0,
            frameskip=self.spec["frameskip"],
            **expand_env(self.spec.get("loader_kwargs", {})),
        )
        from . import frame_cache

        slices, trajectories, _ = frame_cache.attach(slices, trajectories, self.spec, need)
        self.action_dim = slices["train"].action_dim
        self.proprio_dim = getattr(slices["train"], "proprio_dim", None)
        return slices, trajectories

    @staticmethod
    def _loader(dataset, batch_size: int, num_workers: int, train: bool) -> DataLoader:
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=train, drop_last=train and len(dataset) > batch_size,
            num_workers=num_workers, collate_fn=collate_slices, pin_memory=torch.cuda.is_available(),
        )

    def train_loaders(self, seq_len: int, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
        slices, _ = self._load(seq_len)
        return (
            self._loader(slices["train"], batch_size, num_workers, True),
            self._loader(slices["valid"], batch_size, num_workers, False),
        )

    def eval_loader(self, seq_len: int, batch_size: int, num_workers: int) -> DataLoader:
        return self._loader(self._load(seq_len, need=("valid",))[0]["valid"], batch_size, num_workers, False)

    def _encoder(self) -> FrozenDinoEncoder:
        use_thread0(self.thread0)
        return FrozenDinoEncoder(self.spec.get("encoder", "dinov2_vits14"), self.spec.get("image_size", 224))

    def build_model(self, model_cfg: Dict[str, Any]) -> LeHamiWorldModel:
        model_cfg = dict(model_cfg)
        use_proprio = bool(model_cfg.pop("proprio", False))
        if self.action_dim is None:
            self._load(2, need=())
        if use_proprio and not self.proprio_dim:
            raise ValueError("model.proprio is true but the dataset has no proprio")
        encoder = self._encoder()
        return LeHamiWorldModel(
            enc_dim=encoder.emb_dim, num_patches=encoder.num_patches, action_dim=self.action_dim,
            encoder=encoder, proprio_dim=self.proprio_dim if use_proprio else 0, **model_cfg,
        )

    def load_model(self, checkpoint: Path, device: torch.device) -> LeHamiWorldModel:
        return load_model(checkpoint, device, encoder=self._encoder())[0]

    def plan(self, model: LeHamiWorldModel, out_dir: Path, device: torch.device, pairs_file: Path) -> Dict[str, Any]:
        """Plans with ``model`` in the simulator. Without ``pairs_file`` the start/goal pairs are sampled
        as thread0 does and stored there; with it they are read from it.

        ``plan.pairs_file`` of the spec replaces ``pairs_file``: that file must exist and hold ``n_evals`` pairs,
        and the result then also has ``pairs_file`` and ``pairs_sha256``."""
        use_thread0(self.thread0)
        spec = self.spec["plan"]
        protocol = deep_merge(plan_protocol(self.thread0, spec), spec.get("lehami_overrides") or {})
        fixed = fixed_pairs_file(spec)
        if fixed is not None:
            if not fixed.is_file():
                raise FileNotFoundError(f"start/goal pair file not found: {fixed} (pairs are never sampled here)")
            if pair_count(fixed) != int(protocol["n_evals"]):
                raise ValueError(f"{fixed} has {pair_count(fixed)} pairs but the config plans {protocol['n_evals']}")
            pairs_file = fixed
        reuse = pairs_file.is_file()
        cfg = dict(protocol, goal_source="file", goal_file_path=str(pairs_file.resolve())) if reuse else protocol
        _, trajectories = self._load(model.history + 1, need=("valid",))
        result = run_planning(
            PlanningAdapter(model), trajectories["valid"], self.spec["env"], self.spec["frameskip"], cfg, out_dir
        )
        if not reuse:
            shutil.copyfile(out_dir / "plan_targets.pkl", pairs_file)
        result = dict(result, protocol=protocol, pairs="reused" if reuse else "sampled")
        if fixed is not None:
            result.update(pairs_file=str(spec["pairs_file"]), pairs_sha256=file_sha256(fixed))
        return result

    def baseline(self, out_dir: Path, pairs_file: Path) -> Dict[str, Any]:
        """thread0's own planning entry point with the DINO-WM checkpoint, on the pairs of ``pairs_file``."""
        use_thread0(self.thread0)
        import plan

        baseline = self.spec["baseline"]
        protocol = plan_protocol(self.thread0, self.spec["plan"])
        fixed = fixed_pairs_file(self.spec["plan"])
        if fixed is not None:  # plan.pairs_file: an external, existing file replaces the pairs of this output directory
            if not fixed.is_file():
                raise FileNotFoundError(f"start/goal pair file not found: {fixed} (pairs are never sampled here)")
            if pair_count(fixed) != int(protocol["n_evals"]):
                raise ValueError(f"{fixed} has {pair_count(fixed)} pairs but the config plans {protocol['n_evals']}")
            pairs_file = fixed
        checkpoint = {
            "ckpt_base_path": expand_env(baseline["ckpt_base_path"]),
            "model_name": baseline["model_name"],
            "model_epoch": baseline.get("model_epoch", "latest"),
        }
        cfg = dict(
            protocol, goal_source="file", goal_file_path=str(pairs_file.resolve()), saved_folder=str(out_dir),
            **checkpoint,
        )
        from . import frame_cache

        frame_cache.activate(self.spec, need=("valid",))  # thread0 builds its own dataset here; same frames, from the cache
        with working_dir(out_dir), recorded_final_states() as record, recorded_planning_times(plan.PlanWorkspace) as timing:
            metrics = plan.planning_main(cfg)
            episodes = episode_metrics(record)
            timing_info = add_planning_times(metrics, episodes, timing)
        out = {"protocol": protocol, "checkpoint": checkpoint, "metrics": metrics,
               "episodes": episodes, "planning_timing": timing_info}
        if fixed is not None:
            out.update(pairs_file=str(self.spec["plan"]["pairs_file"]), pairs_sha256=file_sha256(fixed))
        return jsonable(out)


def make_benchmark(spec: Dict[str, Any], seed: int, thread0_dir: str):
    kind = spec.get("type")
    if kind == "synthetic":
        return SyntheticBenchmark(spec, seed)
    if kind == "thread0":
        return Thread0Benchmark(spec, seed, thread0_dir)
    if kind == "synthetic_proprio":  # selftest only
        return SyntheticProprioBenchmark(spec, seed)
    if kind == "synthetic_arms":  # selftest only (experiments 031-037); imported here because that module imports this one
        from .pusht_protocol import SyntheticArmsBenchmark

        return SyntheticArmsBenchmark(spec, seed)
    raise ValueError(f"unknown benchmark type {kind!r}; use 'synthetic' or 'thread0'")
