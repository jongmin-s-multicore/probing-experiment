"""Pass / fail rules of the DMControl experiments (spec 7.9): ``mean_gain``, ``gate`` and ``seed_range_ratio`` on the
``summary`` that ``lehami/dmc_runner.py`` writes into ``results.json``. This is a separate file from ``lehami/verdict.py``
(Push-T rules, owned by the Push-T experimenter); the status strings are the same.

``summary`` layout (per experiment)::

    {"plan": {arm: {label: {seed: {"return", "reach", "hold", "returns": [per init state], "init_seeds", ...}}}},
     "random": {"return", "returns", "init_seeds", ...},
     "selected_lambda": {"pooled_multiple": m | None, "per_seed": {seed: label}}, "data": {"dataset_sha256", ...}, "cem": {...}}

A rule is ``not_evaluable`` (with ``reason``) when a result it needs is missing, the dataset sha256 differs, the evaluation init
states or the CEM settings differ, or the run is a smoke run. Tolerance 1e-9 at the boundary.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MET, NOT_MET, NOT_EVALUABLE = "criterion_met", "criterion_not_met", "not_evaluable"
TOLERANCE = 1e-9


def label_for(multiple: float) -> str:
    return f"m{float(multiple):g}"


def seed_values(summary: Dict[str, Any], arm: str, label_of_seed, metric: str, seeds: Sequence[int]) -> Dict[int, Any]:
    """``{seed: metric value}`` of ``summary.plan[arm][label][seed]``; ``label_of_seed(seed)`` gives the label."""
    out = {}
    for s in seeds:
        label = label_of_seed(s)
        node = (((summary.get("plan") or {}).get(arm) or {}).get(label) or {}).get(str(s))
        if not node or metric not in node:
            raise KeyError(f"plan/{arm}/{label}/{s}/{metric}")
        out[int(s)] = node
    return out


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int, seed: int, level: float) -> Dict[str, Any]:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape or x.size == 0:
        return {"error": "lists differ in length"}
    d = x - y
    rng = np.random.RandomState(seed)
    means = np.array([d[rng.randint(0, d.size, d.size)].mean() for _ in range(n)])
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)], "n_pairs": int(d.size), "n_resamples": n,
            "seed": seed, "level": level, "pairs": "evaluation init states, each averaged over the training seeds"}


def _per_init_mean(nodes: Dict[int, Any], metric_list_key: str) -> List[float]:
    arr = np.asarray([nodes[s][metric_list_key] for s in sorted(nodes)], float)
    return arr.mean(axis=0).tolist()


def mean_gain(own: Dict[int, Any], ref: Dict[int, Any], metric: str, margin: float, report: Dict[str, Any]) -> Dict[str, Any]:
    """``mean over seeds (own) - mean over seeds (ref) >= margin`` on the same init states. ``own`` / ``ref`` map seed to the
    plan node (``return`` / ``hold`` mean and ``<metric>s`` / ``hold_list`` per init state)."""
    list_key = {"return": "returns", "hold": "hold_list", "reach": "reach_list"}[metric]
    own_mean = float(np.mean([own[s][metric] for s in sorted(own)]))
    ref_mean = float(np.mean([ref[s][metric] for s in sorted(ref)]))
    out = {"metric": metric, "margin": float(margin), "own_mean": own_mean, "reference_mean": ref_mean,
           "own_per_seed": {str(s): own[s][metric] for s in sorted(own)},
           "reference_per_seed": {str(s): ref[s][metric] for s in sorted(ref)},
           "gain": own_mean - ref_mean, "passed": bool(own_mean - ref_mean >= margin - TOLERANCE)}
    pb = report.get("paired_bootstrap")
    if pb:
        try:
            out["paired_bootstrap"] = paired_bootstrap(_per_init_mean(own, list_key), _per_init_mean(ref, list_key),
                                                       pb["n_resamples"], pb["seed"], pb["level"])
        except (KeyError, ValueError) as error:
            out["paired_bootstrap"] = {"error": repr(error)}
    return out


def same_protocol(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    """Reasons why two plan nodes are not comparable (init states or CEM settings differ)."""
    why = []
    if a.get("init_seeds") != b.get("init_seeds"):
        why.append("evaluation init seeds differ")
    for key in ("cem", "obs_history", "record_steps", "plan_seed"):
        if a.get(key) != b.get(key):
            why.append(f"{key} differs")
    return why


def seed_range_ratio(own_values: Sequence[float], ref_values: Sequence[float], max_ratio: float) -> Dict[str, Any]:
    """(max - min over seeds)(own) / (max - min)(ref) <= max_ratio; ``not_evaluable`` if the reference range is 0."""
    own_range = float(max(own_values) - min(own_values))
    ref_range = float(max(ref_values) - min(ref_values))
    if ref_range == 0:
        return {"status": NOT_EVALUABLE, "reason": "the reference seed range is 0", "own_range": own_range}
    ratio = own_range / ref_range
    return {"status": MET if ratio <= max_ratio + TOLERANCE else NOT_MET, "ratio": ratio, "own_range": own_range,
            "reference_range": ref_range, "max_ratio": max_ratio}


def gate_dinowm_vs_random(summary: Dict[str, Any], arm: str, label: str, seeds: Sequence[int], margin: float,
                          smoke: bool) -> Dict[str, Any]:
    """G029 / G030: mean over seeds of the DINO-WM return minus the return of the random control >= margin."""
    out: Dict[str, Any] = {"rule": "gate", "metric": "return", "arm": arm, "reference": "random", "margin": float(margin),
                           "status": NOT_EVALUABLE}
    try:
        nodes = seed_values(summary, arm, lambda s: label, "return", seeds)
        random_node = summary["random"]
    except KeyError as error:
        out["reason"] = f"missing result: {error}"
        return out
    if any(nodes[s].get("init_seeds") != random_node.get("init_seeds") for s in nodes):
        out["reason"] = "the random control was run on other init states"
        return out
    own = float(np.mean([nodes[s]["return"] for s in sorted(nodes)]))
    out.update(own_mean=own, random_mean=float(random_node["return"]), gain=own - float(random_node["return"]),
               per_seed={str(s): nodes[s]["return"] for s in sorted(nodes)})
    if smoke:
        out["reason"] = "smoke run"
        return out
    out["status"] = MET if own - float(random_node["return"]) >= margin - TOLERANCE else NOT_MET
    return out
