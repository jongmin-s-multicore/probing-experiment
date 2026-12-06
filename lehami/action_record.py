"""Optional recording of the executed actions of a plan unit (user decision 2026-12-06). OFF by default: nothing is stored
and no code path of the runners changes unless it is switched on.

Switch (either): top-level config key ``record_actions: true`` or the environment variable ``LEHAMI_RECORD_ACTIONS=1``.
When on, a runner's plan unit writes ``<unit stem>.actions.npz`` next to its unit json (after the json is written):
``episode_ids`` (N,), ``actions`` (N, T, A) in simulator units, ``action_len`` (N,) = number of actions after which success
is judged (Push-T: the env steps of thrown MPC iterations up to the first success; DMC: T).
The unit json itself is never changed. Hooks: ``dmc_mpc.run_episode`` (``put_dmc``), ``benchmarks.run_planning``
(``wrap_pusht_planner``); flush calls in the runners' ``run_unit``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ON = False
_DMC: List[Any] = []
_PUSHT: Dict[str, Any] = {}


def begin(cfg: Optional[Dict[str, Any]] = None) -> bool:
    """Called at the start of a unit: decides the switch and clears old data."""
    global _ON
    _ON = bool((cfg or {}).get("record_actions")) or os.environ.get("LEHAMI_RECORD_ACTIONS", "") not in ("", "0")
    clear()
    return _ON


def enable() -> None:
    global _ON
    _ON = True
    clear()


def enabled() -> bool:
    return _ON


def clear() -> None:
    _DMC.clear()
    _PUSHT.clear()


def put_dmc(init_seed: int, actions: np.ndarray) -> None:
    if _ON:
        _DMC.append((int(init_seed), np.asarray(actions, dtype=np.float32)))


def wrap_pusht_planner(workspace, frameskip: int):
    """Wraps ``workspace.planner.plan`` (instance attribute) to keep the executed actions; returns an undo function."""
    planner = workspace.planner
    original = planner.plan

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        actions, action_len = out
        a = actions.detach().cpu()
        b, t, fd = a.shape
        exec_a = a.reshape(b, t, frameskip, fd // frameskip).reshape(b, t * frameskip, fd // frameskip)  # "b t (f d) -> b (t f) d"
        exec_a = workspace.evaluator.preprocessor.denormalize_actions(exec_a).numpy()
        steps = exec_a.shape[1]
        alen = np.asarray(action_len, dtype=np.float64) * frameskip
        alen = np.where(np.isinf(alen), steps, alen).astype(np.int64)
        _PUSHT.update(actions=exec_a.astype(np.float32), action_len=alen)
        return out

    planner.plan = wrapped

    def undo():
        if "plan" in vars(planner):
            del planner.plan

    return undo


def flush(unit_json: Path, episode_ids: Optional[List[int]] = None) -> Optional[Path]:
    """Writes the sidecar next to ``unit_json`` if something was recorded. No-op when the switch is off."""
    if not _ON:
        return None
    side = Path(unit_json).with_name(Path(unit_json).stem + ".actions.npz")
    if _DMC:
        ids = np.array([i for i, _ in _DMC], dtype=np.int64)
        acts = np.stack([a for _, a in _DMC])
        alen = np.full(len(ids), acts.shape[1], dtype=np.int64)
    elif _PUSHT:
        acts, alen = _PUSHT["actions"], _PUSHT["action_len"]
        ids = np.arange(len(acts), dtype=np.int64) if episode_ids is None else np.asarray(episode_ids, dtype=np.int64)
    else:
        return None
    tmp = side.with_name(side.name + ".tmp.npz")
    np.savez(tmp, episode_ids=ids, actions=acts, action_len=alen)
    tmp.replace(side)
    clear()
    return side
