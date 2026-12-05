"""Pass/fail rules for the planning results of an experiment run, fixed in the config before the run.

``criteria`` in the experiment config, per benchmark::

    metric: success     # key of the environment's goal test per start/goal pair
    rule: gain          # gain:      mean(model) - mean(reference) >= margin
                        # reduction: 1 - mean(model) / mean(reference) >= margin
    margin: 0.10

The trained model has to pass against two references on the same pairs, for every training seed:
``start`` (the start states, i.e. not acting) and ``untrained`` (the same planner with an untrained model).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

MET, NOT_MET, NOT_EVALUABLE = "criterion_met", "criterion_not_met", "not_evaluable"
TOLERANCE = 1e-9  # a difference of rates such as 0.3 - 0.2 is 0.09999999999999998 in floating point


def _mean(values: Sequence[Any]) -> float:
    return sum(float(v) for v in values) / len(values)


def _score(value: float, reference: float, rule: str) -> Optional[float]:
    if rule == "gain":
        return value - reference
    if rule == "reduction":
        return None if reference == 0 else 1.0 - value / reference
    raise ValueError(f"unknown rule {rule!r}; use 'gain' or 'reduction'")


def judge_benchmark(criterion: Dict[str, Any], result: Dict[str, Any], seeds: List[int], smoke: bool) -> Dict[str, Any]:
    """Judges one benchmark from its stage results (``{"seeds": {seed: {"plan": ...}}, "untrained": ...}``)."""
    metric, rule, margin = criterion["metric"], criterion["rule"], float(criterion["margin"])
    out: Dict[str, Any] = {"metric": metric, "rule": rule, "margin": margin, "status": NOT_EVALUABLE, "seeds": {}}
    try:
        untrained = result["untrained"]["episodes"][metric]
        plans = {seed: result["seeds"][str(seed)]["plan"] for seed in seeds}
        values = {seed: plan["episodes"][metric] for seed, plan in plans.items()}
        starts = {seed: plan["start"]["episodes"][metric] for seed, plan in plans.items()}
    except (KeyError, TypeError) as error:
        out["reason"] = f"missing result: {error!r}"
        return out
    sizes = {len(untrained)} | {len(v) for v in values.values()} | {len(v) for v in starts.values()}
    if len(sizes) != 1:
        out["reason"] = f"different numbers of start/goal pairs: {sorted(sizes)}"
        return out

    out.update(num_pairs=len(untrained), untrained=_mean(untrained))
    baseline = (result.get("baseline") or {}).get("episodes", {}).get(metric)
    if baseline:
        out["dino_wm"] = _mean(baseline)  # reported next to the verdict, not part of the rule
    for seed in seeds:
        value, start = _mean(values[seed]), _mean(starts[seed])
        vs_start, vs_untrained = _score(value, start, rule), _score(value, out["untrained"], rule)
        entry = {"value": value, "start": start, "vs_start": vs_start, "vs_untrained": vs_untrained}
        if vs_start is None or vs_untrained is None:
            out["seeds"][str(seed)] = entry
            out["reason"] = "a reference mean is 0, so the reduction is undefined"
            return out
        entry["passed"] = min(vs_start, vs_untrained) >= margin - TOLERANCE
        out["seeds"][str(seed)] = entry
    if smoke:
        out["reason"] = "smoke run"
        return out
    out["status"] = MET if all(entry["passed"] for entry in out["seeds"].values()) else NOT_MET
    return out


PAIRED_MODELS = ("lehami", "dinowm")


def judge_paired(criterion: Dict[str, Any], result: Dict[str, Any], seeds: List[int], smoke: bool) -> Dict[str, Any]:
    """Rule ``paired_difference`` (experiment 026): per training seed, ``cell(lehami)[metric] - cell(dinowm)[metric] >= margin``
    at rollout ``step``, models paired by seed number; all seeds must pass.

    ``result["seeds"][seed]["probe"][model]["steps"][step]`` are the probe cells (``cloth_probe.cell``). Precondition
    (``criterion["precondition"]``): for every seed and both models, ``cell[step p][metric] - cell[step p][control_metric]
    >= margin_p`` (the size is linearly readable from the real frame encoding, above a label-permutation control). A missing
    or non-finite number, a smoke run, or a failed precondition gives ``not_evaluable``; the criterion is not touched."""
    metric, step, margin = criterion["metric"], int(criterion["step"]), float(criterion["margin"])
    pre = criterion.get("precondition") or {}
    out: Dict[str, Any] = {"metric": metric, "rule": "paired_difference", "step": step, "margin": margin,
                           "status": NOT_EVALUABLE, "seeds": {}, "precondition": {}}

    def cell_of(seed: int, model: str, k: int) -> Dict[str, Any]:
        return result["seeds"][str(seed)]["probe"][model]["steps"][str(k)]

    try:
        values = {seed: {m: float(cell_of(seed, m, step)[metric]) for m in PAIRED_MODELS} for seed in seeds}
        gaps = {}
        if pre:
            p_step = int(pre["step"])
            gaps = {seed: {m: float(cell_of(seed, m, p_step)[metric]) - float(cell_of(seed, m, p_step)[pre["control_metric"]])
                           for m in PAIRED_MODELS} for seed in seeds}
    except (KeyError, TypeError, ValueError) as error:
        out["reason"] = f"missing result: {error!r}"
        return out
    flat = [v for d in values.values() for v in d.values()] + [v for d in gaps.values() for v in d.values()]
    if not all(math.isfinite(v) for v in flat):
        out["reason"] = "a read-out number is NaN or infinite"
        return out
    for seed in seeds:
        diff = values[seed]["lehami"] - values[seed]["dinowm"]
        out["seeds"][str(seed)] = {"lehami": values[seed]["lehami"], "dinowm": values[seed]["dinowm"], "difference": diff,
                                   "passed": diff >= margin - TOLERANCE}
    if pre:
        out["precondition"] = {"step": int(pre["step"]), "margin": float(pre["margin"]), "control_metric": pre["control_metric"], "seeds": {}}
        for seed in seeds:
            out["precondition"]["seeds"][str(seed)] = {
                m: {"gap": gaps[seed][m], "passed": gaps[seed][m] >= float(pre["margin"]) - TOLERANCE} for m in PAIRED_MODELS}
        out["precondition"]["passed"] = all(e["passed"] for s in out["precondition"]["seeds"].values() for e in s.values())
    if smoke:
        out["reason"] = "smoke run"
        return out
    if pre and not out["precondition"]["passed"]:
        out["reason"] = "precondition failed: the size is not linearly readable from the real frame encoding for every seed and model"
        return out
    out["status"] = MET if all(e["passed"] for e in out["seeds"].values()) else NOT_MET
    return out


def judge(criteria: Dict[str, Any], datasets: Dict[str, Any], seeds: List[int], smoke: bool) -> Dict[str, Any]:
    return {
        name: (judge_paired if criterion.get("rule") == "paired_difference" else judge_benchmark)(
            criterion, datasets.get(name) or {}, seeds, smoke)
        for name, criterion in criteria.items()
    }
