"""Shared protocol code of the Push-T experiments 031-037: settings and arms, pair files, references and verdicts.

No torch / thread0 import at module level except what ``benchmarks`` needs; thread0 is only reached through
``pusht_eval`` (real data) and the planner classes hydra instantiates.

Contents
* ``setting_planner`` / ``resolve_arm``: a CEM setting {H, k, S, topk, opt_steps, warm_start} -> the ``planner`` dict
  of thread0's planning config (spec 4.2, 4.3). H == k == success-check interval uses thread0's own ``MPCPlanner``
  (024's behaviour); every other setting uses ``lehami.pusht_mpc.WarmStartMPCPlanner``.
* ``selected_planner.json`` (written by 031, read by ``dinowm_eval.read_tuned_planner`` and ``resolve_arm``).
* ``pairs_info`` / ``pairs_overlap``: sha256, pair count and overlap check of pair files.
* ``judge_criteria``: the rules ``mean_gain`` and ``seed_range_ratio`` of spec 7.9 (not in ``verdict.py``, which is not
  owned by this work) and ``paired_bootstrap``.
* ``SyntheticArmsBenchmark`` (``type: synthetic_arms``): selftest only, the CPU fixture of 031-037.
"""
from __future__ import annotations

import json
import math
import pickle
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .benchmarks import (REPO_ROOT, SyntheticProprioBenchmark, deep_merge, file_sha256, jsonable, mean_metrics,
                         pair_count)
from .evaluate import null_non_finite

DEFAULT_MPC = "planning.mpc.MPCPlanner"
WARM_MPC = "lehami.pusht_mpc.WarmStartMPCPlanner"
SELECTED_FORMAT = "031_selected_planner_v1"
TOLERANCE = 1e-9
MET, NOT_MET, NOT_EVALUABLE = "criterion_met", "criterion_not_met", "not_evaluable"
CEM_TARGET = "planning.cem.CEMPlanner"


# ------------------------------------------------------------------------------------------------ files


def read_json(path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json_atomic(path, data: Any) -> None:
    """``null_non_finite`` + temp file + rename: a stage file is either complete or absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(null_non_finite(jsonable(data)), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def pairs_info(path) -> Dict[str, Any]:
    path = Path(path)
    return {"file": str(path), "sha256": file_sha256(path), "n_pairs": pair_count(path)}


def _pair_states(path) -> np.ndarray:
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    return np.concatenate([np.asarray(data["state_0"], float).reshape(len(data["state_0"]), -1),
                           np.asarray(data["state_g"], float).reshape(len(data["state_g"]), -1)], axis=1)


def pairs_overlap(search_file, eval_file) -> Dict[str, Any]:
    """Number of search pairs whose (start, goal) state equals one of the evaluation pairs, and the same for the
    start state alone. The spec asks for disjoint selection and evaluation pairs (4.2); this only reports."""
    a, b = _pair_states(search_file), _pair_states(eval_file)
    half = a.shape[1] // 2
    same_pair = sum(any(np.allclose(x, y) for y in b) for x in a)
    same_start = sum(any(np.allclose(x[:half], y[:half]) for y in b) for x in a)
    return {"search_pairs": int(len(a)), "eval_pairs": int(len(b)), "identical_pairs": int(same_pair),
            "identical_start_states": int(same_start), "disjoint": same_pair == 0}


# ------------------------------------------------------------------------------------------------ settings and arms


def check_every_of(plan_spec: Dict[str, Any]) -> int:
    return int(plan_spec["success_check"]["every_actions"])


def setting_planner(setting: Dict[str, Any], plan_spec: Dict[str, Any]) -> Dict[str, Any]:
    """``setting`` = H, k, S, warm_start (+ optional topk, opt_steps, var_scale) -> thread0 ``planner`` dict.

    ``max_iter = budget / k``; the budget must be a multiple of k. ``topk`` defaults to 10 % of S (thread0's 30 of 300),
    ``opt_steps`` to ``plan_spec.fixed_opt_steps`` or 30. The planner class is thread0's ``MPCPlanner`` only when
    H == k == the success-check interval (then nothing differs from 024); otherwise ``WarmStartMPCPlanner`` with
    ``check_every``, ``arm_horizon``, ``arm_n_taken`` (it re-applies H and k after ``PlanWorkspace`` overwrote them
    with ``goal_H``) and ``warm_start``."""
    h, k, s = int(setting["H"]), int(setting["k"]), int(setting["S"])
    budget, every = int(plan_spec["budget"]["env_actions"]), check_every_of(plan_spec)
    if budget % k:
        raise ValueError(f"n_taken_actions {k} does not divide the budget {budget}")
    topk = int(setting.get("topk") or max(1, int(round(0.1 * s))))
    sub = {"target": CEM_TARGET, "horizon": h, "num_samples": s, "topk": topk,
           "opt_steps": int(setting.get("opt_steps", 30)), "var_scale": setting.get("var_scale", 1), "eval_every": 1}
    planner: Dict[str, Any] = {"max_iter": budget // k, "n_taken_actions": k, "sub_planner": sub, "name": "mpc_cem"}
    if h == k == every:
        planner["_target_"] = DEFAULT_MPC
    else:
        planner.update(_target_=WARM_MPC, check_every=every, arm_horizon=h, arm_n_taken=k,
                       warm_start=bool(setting.get("warm_start", True)))
    return planner


def planner_setting(planner: Dict[str, Any]) -> Dict[str, Any]:
    """The setting of a ``planner`` dict (inverse of ``setting_planner``), for the result files."""
    sub = planner["sub_planner"]
    return {"H": int(sub["horizon"]), "k": int(planner["n_taken_actions"]), "S": int(sub["num_samples"]),
            "topk": int(sub["topk"]), "opt_steps": int(sub["opt_steps"]), "var_scale": sub.get("var_scale", 1),
            "warm_start": bool(planner.get("warm_start", False)) if "warm_start" in planner else None,
            "max_iter": planner.get("max_iter"), "planner_class": planner.get("_target_")}


def default_setting(plan_spec: Dict[str, Any]) -> Dict[str, Any]:
    """The ``default`` arm (thread0's ``pusht_mpc``) as a setting."""
    spec = plan_spec["arms"]["default"]["planner"]
    sub = spec["sub_planner"]
    return {"H": sub["horizon"], "k": spec["n_taken_actions"], "S": sub["num_samples"], "topk": sub["topk"],
            "opt_steps": sub["opt_steps"], "var_scale": sub.get("var_scale", 1), "warm_start": False}


def read_selected(path, plan_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """031's ``selected_planner.json`` -> a setting. With ``plan_spec`` the budget and the success-check schedule in
    the file must equal the experiment's (otherwise the comparison is not on the same protocol)."""
    data = read_json(path)
    if data is None:
        raise FileNotFoundError(f"{path} is missing or not a JSON object")
    if data.get("format") != SELECTED_FORMAT:
        raise ValueError(f"{path}: format {data.get('format')!r}, expected {SELECTED_FORMAT!r}")
    if plan_spec is not None:
        for key, own in (("budget", plan_spec["budget"]), ("success_check", plan_spec["success_check"])):
            if data.get(key) != own:
                raise ValueError(f"{path}: {key} {data.get(key)} differs from this experiment's {own}")
    sub = data["sub_planner"]
    return {"H": sub["horizon"], "k": data["n_taken_actions"], "S": sub["num_samples"], "topk": sub["topk"],
            "opt_steps": sub["opt_steps"], "var_scale": sub.get("var_scale", 1), "warm_start": data["warm_start"],
            "setting_id": data.get("setting_id")}


def wallclock_samples(num_samples: int) -> Dict[str, int]:
    return {"S": int(num_samples), "topk": max(1, int(round(0.1 * num_samples)))}


def resolve_arm(arm: str, plan_spec: Dict[str, Any], root: Path, wallclock_file: Optional[Path] = None
                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(planner dict, setting)`` of an arm of ``plan_spec["arms"]`` (spec 4.3).

    * ``default``: ``arms.default.planner``.
    * ``tuned``: ``arms.tuned.planner_file`` (031's file, format checked, protocol checked).
    * ``wallclock``: the ``tuned`` setting with S (and topk = 10 % of S) from ``wallclock_file`` (the ``wallclock_select``
      unit's output)."""
    spec = plan_spec["arms"][arm]
    if arm == "default":
        setting = default_setting(plan_spec)
    elif arm == "tuned":
        setting = read_selected(root / spec["planner_file"], plan_spec)
    elif arm == "wallclock":
        base = plan_spec["arms"][spec.get("base_arm", "tuned")]
        setting = read_selected(root / base["planner_file"], plan_spec)
        chosen = read_json(wallclock_file) if wallclock_file else None
        if not chosen or "num_samples" not in chosen:
            raise FileNotFoundError(f"wallclock selection file {wallclock_file} is missing")
        setting.update(wallclock_samples(chosen["num_samples"]))
    else:
        raise KeyError(f"unknown arm {arm!r}")
    return setting_planner(setting, plan_spec), setting


# ------------------------------------------------------------------------------------------------ statistics


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int, seed: int, level: float) -> Dict[str, Any]:
    """Mean of ``a - b`` per pair and its pair-bootstrap interval (spec 4.6)."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape or x.size == 0:
        return {"error": f"lists differ in length ({x.shape} vs {y.shape})"}
    d = x - y
    rng = np.random.RandomState(seed)
    means = np.array([d[rng.randint(0, d.size, d.size)].mean() for _ in range(n)])
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)], "n_pairs": int(d.size), "n_resamples": int(n),
            "seed": int(seed), "level": float(level)}


def seed_stats(per_seed: Dict[str, float], ddof: int = 1) -> Dict[str, Any]:
    values = list(per_seed.values())
    out = {"per_seed": dict(per_seed), "mean": float(np.mean(values)) if values else None,
           "min": float(min(values)) if values else None, "max": float(max(values)) if values else None}
    out["std"] = float(np.std(values, ddof=ddof)) if len(values) > ddof else None
    out["range"] = out["max"] - out["min"] if values else None
    return out


# ------------------------------------------------------------------------------------------------ references / verdict


def _planner_key(protocol: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What has to be equal for two plan results to be on the same planner setting (the objective's alpha is not part of
    it: 037 plans with a different cost on purpose and records alpha next to it).

    ``warm_start`` only matters for H > k. A planner dict without the key and with H > k is read as warm: that is what
    ``lehami.dinowm_mpc.PeriodicCheckMPCPlanner`` does."""
    planner = (protocol or {}).get("planner")
    if not isinstance(planner, dict) or not isinstance(planner.get("sub_planner"), dict):
        return None
    sub = planner["sub_planner"]
    k, h = planner.get("n_taken_actions"), sub.get("horizon")
    warm = None if h == k else bool(planner.get("warm_start", True))
    return {"k": k, "max_iter": planner.get("max_iter"), "H": h, "S": sub.get("num_samples"),
            "topk": sub.get("topk"), "opt_steps": sub.get("opt_steps"), "warm_start_effective": warm}


def read_reference(ref: Dict[str, Any], arm: str, seeds: Sequence[int], root: Path
                   ) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Per-seed plan results of the experiment ``ref`` (a ``reference`` / ``report_only`` entry of the config).

    Layouts (``ref["dir"]`` is an output directory relative to the repository root):
    * ``model: m`` (028): ``pusht/plan_<m>_<arm>.json``, one entry, key ``"-"``.
    * ``stage: evaluate_selected`` (031): ``evaluate_selected/s<seed>.json`` (arm must be ``tuned``).
    * ``stage: plan``: ``pusht/s<seed>/plan_<arm>.json`` (032-037), else, for arm ``default`` only, 024's
      ``<dataset>/s<seed>/plan.json`` (``ref["dataset"]``, default ``pusht``).
    Returns ``(entries, missing paths)``; every entry has ``success`` and may have ``pairs_sha256`` / ``protocol``."""
    base = root / ref["dir"]
    entries: Dict[str, Dict[str, Any]] = {}
    missing: List[str] = []
    if "model" in ref:
        candidates = [("-", [base / "pusht" / f"plan_{ref['model']}_{arm}.json"])]
    elif ref.get("stage") == "evaluate_selected":
        candidates = [(str(s), [base / "evaluate_selected" / f"s{s}.json"]) for s in seeds] if arm == "tuned" else []
    else:
        ds = ref.get("dataset", "pusht")
        candidates = []
        for s in seeds:
            files = [base / ds / f"s{s}" / f"plan_{arm}.json"]
            if arm == "default":
                files.append(base / ds / f"s{s}" / "plan.json")
            candidates.append((str(s), files))
    if not candidates:
        missing.append(f"{ref['dir']}: no result layout for arm {arm!r}")
    for key, files in candidates:
        data = next((read_json(f) for f in files if f.is_file()), None)
        if data is None or not isinstance((data.get("episodes") or {}).get("success"), list):
            missing.append(str(files[0]))
            continue
        entries[key] = {"success": [float(x) for x in data["episodes"]["success"]],
                        "pairs_sha256": data.get("pairs_sha256"), "protocol": data.get("protocol"),
                        "smoke": bool(data.get("smoke")), "source": str(files[0])}
    return entries, missing


def judge_criterion(name: str, crit: Dict[str, Any], own: Dict[str, Dict[str, Dict[str, Any]]], refs: Dict[str, Any],
                    seeds: Sequence[int], root: Path, smoke: bool, bootstrap: Optional[Dict[str, Any]] = None,
                    same_planner: bool = True) -> Dict[str, Any]:
    """One criterion of the config (rules ``mean_gain``, ``seed_range_ratio``; spec 7.9).

    ``own[arm][seed]`` = this experiment's plan result (``success`` list, ``pairs_sha256``, ``protocol``, ``smoke``).
    ``same_planner=False`` (031: the selected setting against 024's own, different by design) skips the equality check
    of the planner settings between this experiment and the reference and records both. Every arm of ``crit["arms"]`` has
    to meet the rule. ``not_evaluable`` (with ``reason``): smoke run, own or reference
    result missing, pair files / number of pairs / planner settings differ."""
    rule, arms = crit["rule"], list(crit.get("arms") or ["default"])
    out: Dict[str, Any] = {"rule": rule, "arms": arms, "reference": crit["reference"], "status": NOT_EVALUABLE,
                           "arm_results": {}}
    for key in ("margin", "max_ratio", "metric"):
        if key in crit:
            out[key] = crit[key]
    if rule not in ("mean_gain", "seed_range_ratio"):
        out["reason"] = f"unknown rule {rule!r}"
        return out
    ref_spec = refs.get(crit["reference"])
    if ref_spec is None:
        out["reason"] = f"reference {crit['reference']!r} is not in the config"
        return out
    reasons: List[str] = []
    if smoke:
        reasons.append("smoke run")
    passed: List[bool] = []
    for arm in arms:
        node: Dict[str, Any] = {}
        out["arm_results"][arm] = node
        mine = own.get(arm) or {}
        lacking = [str(s) for s in seeds if str(s) not in mine]
        if lacking:
            reasons.append(f"{arm}: own plan result missing for seeds {lacking}")
            continue
        ref, missing = read_reference(ref_spec, arm, seeds, root)
        if missing:
            reasons.append(f"{arm}: reference result missing: {missing}")
            continue
        node["reference_source"] = {k: v["source"] for k, v in ref.items()}
        if any(v["smoke"] for v in list(mine.values()) + list(ref.values())):
            reasons.append(f"{arm}: a smoke result is involved")
        sha = {v["pairs_sha256"] for v in list(mine.values()) + list(ref.values())}
        if None in sha or len(sha) != 1:
            reasons.append(f"{arm}: pair file hash differs or is not recorded: {sorted(map(str, sha))}")
            continue
        sizes = {len(v["success"]) for v in list(mine.values()) + list(ref.values())}
        if len(sizes) != 1:
            reasons.append(f"{arm}: different numbers of pairs {sorted(sizes)}")
            continue
        own_keys = [_planner_key(v["protocol"]) for v in mine.values()]
        ref_keys = [_planner_key(v["protocol"]) for v in ref.values()]
        keys = own_keys + ref_keys
        if same_planner and (None in keys or any(k != keys[0] for k in keys)):
            reasons.append(f"{arm}: planner settings differ or are not recorded")
            continue
        if not same_planner and (None in own_keys or any(k != own_keys[0] for k in own_keys)):
            reasons.append(f"{arm}: the seeds of this experiment were not planned with one setting")
            continue
        own_means = {s: float(np.mean(mine[str(s)]["success"])) for s in seeds}
        ref_means = {k: float(np.mean(v["success"])) for k, v in ref.items()}
        node.update(own=seed_stats({str(k): v for k, v in own_means.items()}),
                    reference=seed_stats(ref_means), planner=keys[0], reference_planner=ref_keys[0] if ref_keys else None, pairs_sha256=next(iter(sha)),
                    num_pairs=next(iter(sizes)))
        if rule == "mean_gain":
            gain = node["own"]["mean"] - node["reference"]["mean"]
            node["gain"] = gain
            node["passed"] = bool(gain >= float(crit["margin"]) - TOLERANCE)
            if bootstrap:
                per_pair_own = np.mean([mine[str(s)]["success"] for s in seeds], axis=0)
                per_pair_ref = np.mean([v["success"] for v in ref.values()], axis=0)
                node["paired_bootstrap"] = paired_bootstrap(per_pair_own, per_pair_ref, bootstrap["n_resamples"],
                                                            bootstrap["seed"], bootstrap["level"])
        else:
            if node["reference"]["range"] is None or node["reference"]["range"] <= 0 or len(ref) < 2:
                reasons.append(f"{arm}: the reference's seed range is 0 or it has fewer than two seeds")
                continue
            ratio = node["own"]["range"] / node["reference"]["range"]
            node["range_ratio"] = ratio
            node["passed"] = bool(ratio <= float(crit["max_ratio"]) + TOLERANCE)
        passed.append(node["passed"])
    if reasons:
        out["reason"] = "; ".join(reasons)
    elif passed and len(passed) == len(arms):
        out["status"] = MET if all(passed) else NOT_MET
    return out


# ------------------------------------------------------------------------------------------------ synthetic fixture


class SyntheticArmsBenchmark(SyntheticProprioBenchmark):
    """Selftest only (``type: synthetic_arms``): ``SyntheticProprioBenchmark`` plus the arm-aware methods the runners of
    experiments 031-037 call (``plan_arm``, ``efficiency``, ``rollout_long``). No thread0, no simulator.

    ``plan_arm``: success of pair i is ``u_i < p`` with ``u`` from a RandomState seeded by a hash of the planner
    setting, the pair file's hash and the planning seed; ``p`` rises with S and H and falls with k, so a search over a
    grid has something to select."""

    def check(self, stages) -> List[str]:
        return []

    @staticmethod
    def _success_probability(setting: Dict[str, Any]) -> float:
        p = 0.15 + 0.5 * (1.0 - math.exp(-setting["S"] / 600.0)) + 0.01 * setting["H"] - 0.02 * setting["k"]
        if setting.get("warm_start") and setting["H"] > setting["k"]:
            p += 0.05
        return float(min(0.95, max(0.02, p)))

    def plan_arm(self, model, planner: Dict[str, Any], pairs_file: Path, out_dir: Path, device, alpha: float,
                 seed: int, n_evals: int) -> Dict[str, Any]:
        pairs_file = Path(pairs_file)
        if not pairs_file.is_file():
            raise FileNotFoundError(f"start/goal pair file not found: {pairs_file} (pairs are never sampled here)")
        if pair_count(pairs_file) != n_evals:
            raise ValueError(f"{pairs_file} has {pair_count(pairs_file)} pairs but the run plans {n_evals}")
        setting = planner_setting(planner)
        key = json.dumps([setting, file_sha256(pairs_file), int(seed), int(self.seed)], sort_keys=True, default=str)
        rng = np.random.RandomState(zlib.crc32(key.encode()) & 0x7FFFFFFF)
        success = (rng.random_sample(n_evals) < self._success_probability(setting)).astype(float).tolist()
        out_dir.mkdir(parents=True, exist_ok=True)
        episodes = {"success": success}
        start = {"success": [0.0] * n_evals}
        protocol = {"planner": planner, "objective": {"alpha": alpha}, "seed": seed, "n_evals": n_evals,
                    "goal_H": 5}
        return {"metrics": mean_metrics(episodes), "episodes": episodes,
                "start": {"metrics": mean_metrics(start), "episodes": start}, "protocol": protocol,
                "planner_effective": None, "pairs_file": str(pairs_file), "pairs_sha256": file_sha256(pairs_file),
                "planning_timing": {"definition": "synthetic fixture: none"}}

    def efficiency(self, model, planner: Dict[str, Any], pairs_file: Path, eff_cfg: Dict[str, Any], device,
                   alpha: float, seed: int, pair_index: int = 0) -> Dict[str, Any]:
        """Times ``opt_steps`` model rollouts of S sampled action sequences (the shape of one CEM call)."""
        import statistics
        import time

        import torch

        from .benchmarks import PlanningAdapter
        from .eval_metrics import synchronize_planning_device

        sub, k = planner["sub_planner"], int(planner["n_taken_actions"])
        adapter = PlanningAdapter(model)
        data = self._dataset("train", 2)
        s, h = int(sub["num_samples"]), int(sub["horizon"])
        generator = torch.Generator().manual_seed(seed)
        visual = torch.randn(1, 1, data.num_patches, data.enc_dim, generator=generator).expand(s, -1, -1, -1).to(device)
        obs = {"visual": visual}
        if model.proprio_dim:
            obs["proprio"] = torch.zeros(s, 1, model.proprio_dim, device=device)
        totals, rolls = [], []
        for _ in range(int(eff_cfg["plans"])):
            roll = 0.0
            synchronize_planning_device(device)
            t0 = time.perf_counter()
            for _ in range(int(sub["opt_steps"])):
                act = torch.randn(s, h, data.action_dim, generator=generator).to(device)
                r0 = time.perf_counter()
                adapter.rollout(obs, act)
                roll += time.perf_counter() - r0
            synchronize_planning_device(device)
            totals.append(time.perf_counter() - t0)
            rolls.append(roll)
        keep = int(eff_cfg["discard_first"])
        if len(totals) <= keep:
            raise ValueError("efficiency.plans must be larger than discard_first")
        ms = lambda xs: [1000.0 * x / k for x in xs]  # noqa: E731
        return {"executed_actions_per_plan": k, "plans": len(totals), "discarded_first": keep, "pair_index": pair_index,
                "planner": planner, "total_ms_per_action_median": statistics.median(ms(totals[keep:])),
                "wm_rollout_ms_per_action_median": statistics.median(ms(rolls[keep:])),
                "total_ms_per_action_all": ms(totals), "peak_gpu_memory_allocated_bytes": None,
                "rollout_tokens": model_tokens(model), "scope": "synthetic fixture: model rollouts only"}

    def rollout_long(self, model, rl_cfg: Dict[str, Any], device) -> Dict[str, Any]:
        from .benchmarks import PlanningAdapter
        from .pusht_eval import SyntheticRolloutProvider, rollout_long_core

        longest = max(rl_cfg["horizons"])
        provider = SyntheticRolloutProvider(self._dataset("train", longest + 1), self._dataset("val", longest + 1))
        return rollout_long_core(PlanningAdapter(model), model, provider, rl_cfg, device)


def model_tokens(model) -> Dict[str, Any]:
    """Token counts of one LeHami state (spec 4.4): N_V + N_K, the proprio tokens separately."""
    proprio = 1 if getattr(model, "proprio_dim", 0) else 0
    cfg = model.config
    n_v, n_k = int(cfg["num_v_tokens"]), int(cfg["num_k_tokens"])
    return {"num_v_tokens": n_v, "num_k_tokens": n_k,
            "proprio_tokens_per_stream": proprio, "proprio_tokens_total": 2 * proprio,
            "tokens_per_state_without_proprio": n_v + n_k,
            "context_frames_per_state": int(model.history),
            "note": "per rollout step the predictor sees Z_V and Z_K once; the action is not a token with adaln_zero"}
