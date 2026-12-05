"""Pass/fail rules for the planning results of an experiment run, fixed in the config before the run.

``criteria`` in the experiment config, per benchmark::

    metric: success     # key of the environment's goal test per start/goal pair
    rule: gain          # gain:      mean(model) - mean(reference) >= margin
                        # reduction: 1 - mean(model) / mean(reference) >= margin
    margin: 0.10

The trained model has to pass against two references on the same pairs, for every training seed:
``start`` (the start states, i.e. not acting) and ``untrained`` (the same planner with an untrained model).

Two more rules have their own functions: ``paired_difference`` (``judge_paired``, the read-out of two models paired
by seed) and ``gain_over_reference`` (``judge_reference``, the plan result against the plan result of an earlier
experiment for the same seed, on the same pair file and the same planning protocol).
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
    or non-finite number, a smoke run, or a failed precondition gives ``not_evaluable``; the criterion is not touched.

    ``criterion["models"]`` ``[a, b]`` (default ``["lehami", "dinowm"]``) names the two probe results; the difference is
    ``cell(a) - cell(b)`` and the seed entries are keyed by these names."""
    metric, step, margin = criterion["metric"], int(criterion["step"]), float(criterion["margin"])
    pre = criterion.get("precondition") or {}
    models = tuple(criterion.get("models") or PAIRED_MODELS)
    if len(models) != 2 or models[0] == models[1]:
        raise ValueError(f"paired_difference needs two different models, got {list(models)}")
    first, second = models
    out: Dict[str, Any] = {"metric": metric, "rule": "paired_difference", "step": step, "margin": margin,
                           "status": NOT_EVALUABLE, "seeds": {}, "precondition": {}}
    if "models" in criterion:
        out["models"] = list(models)

    def cell_of(seed: int, model: str, k: int) -> Dict[str, Any]:
        return result["seeds"][str(seed)]["probe"][model]["steps"][str(k)]

    try:
        values = {seed: {m: float(cell_of(seed, m, step)[metric]) for m in models} for seed in seeds}
        gaps = {}
        if pre:
            p_step = int(pre["step"])
            gaps = {seed: {m: float(cell_of(seed, m, p_step)[metric]) - float(cell_of(seed, m, p_step)[pre["control_metric"]])
                           for m in models} for seed in seeds}
    except (KeyError, TypeError, ValueError) as error:
        out["reason"] = f"missing result: {error!r}"
        return out
    flat = [v for d in values.values() for v in d.values()] + [v for d in gaps.values() for v in d.values()]
    if not all(math.isfinite(v) for v in flat):
        out["reason"] = "a read-out number is NaN or infinite"
        return out
    for seed in seeds:
        diff = values[seed][first] - values[seed][second]
        out["seeds"][str(seed)] = {first: values[seed][first], second: values[seed][second], "difference": diff,
                                   "passed": diff >= margin - TOLERANCE}
    if pre:
        out["precondition"] = {"step": int(pre["step"]), "margin": float(pre["margin"]), "control_metric": pre["control_metric"], "seeds": {}}
        for seed in seeds:
            out["precondition"]["seeds"][str(seed)] = {
                m: {"gap": gaps[seed][m], "passed": gaps[seed][m] >= float(pre["margin"]) - TOLERANCE} for m in models}
        out["precondition"]["passed"] = all(e["passed"] for s in out["precondition"]["seeds"].values() for e in s.values())
    if smoke:
        out["reason"] = "smoke run"
        return out
    if pre and not out["precondition"]["passed"]:
        out["reason"] = "precondition failed: the size is not linearly readable from the real frame encoding for every seed and model"
        return out
    out["status"] = MET if all(e["passed"] for e in out["seeds"].values()) else NOT_MET
    return out


def protocol_differences(a: Any, b: Any, prefix: str = "") -> List[str]:
    """Dotted key paths at which two nested dicts differ (a key on one side only counts as a difference;
    ``<protocol>`` stands for the whole value)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(f"{prefix}{key}")
            else:
                out += protocol_differences(a[key], b[key], f"{prefix}{key}.")
        return out
    return [] if a == b else [prefix.rstrip(".") or "<protocol>"]


def judge_reference(criterion: Dict[str, Any], result: Dict[str, Any], seeds: List[int], smoke: bool,
                    reference: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Rule ``gain_over_reference`` (experiment 027): per training seed, ``mean(plan episodes[metric]) -
    mean(reference plan episodes[metric]) >= margin``; all seeds must pass.

    ``result`` holds this run's stage results (``{"seeds": {seed: {"plan": ...}}}``) and ``reference`` the earlier
    experiment's results for the same dataset (one entry of ``experiment.load_reference``'s ``datasets``). The
    comparison is only made on the same start/goal pairs and the same planning protocol, so the verdict is
    ``not_evaluable`` (with ``reason``) when: there is no reference or it has ``missing`` files; a plan result of
    this run or of the reference is missing; the numbers of pairs differ; this run's plan did not read a pair file
    (``pairs`` is not ``"reused"``) or its ``pairs_sha256`` is not the sha256 of the reference's pair file; the
    ``protocol`` dicts differ (the differing key paths go to ``protocol_differences``; dotted paths listed in
    ``criterion["protocol_may_differ"]`` are not compared); or the run is a smoke run.

    Seed entries: ``value``, ``reference``, ``start`` (the start states of this run's plan), ``gain``, ``passed``.
    ``dino_wm`` and ``reference_untrained`` (means of the reference's baseline / untrained episodes, when it has
    them) are reported next to the verdict and are not part of the rule.
    """
    metric, margin = criterion["metric"], float(criterion["margin"])
    allowed = [str(path) for path in criterion.get("protocol_may_differ") or []]
    out: Dict[str, Any] = {"metric": metric, "rule": "gain_over_reference", "margin": margin, "status": NOT_EVALUABLE,
                           "seeds": {}}
    if not reference:
        out["reason"] = "no reference results (the config has no 'reference' for this dataset)"
        return out
    for key, stage in (("dino_wm", "baseline"), ("reference_untrained", "untrained")):
        episodes = ((reference.get(stage) or {}).get("episodes") or {}).get(metric)
        if episodes:
            out[key] = _mean(episodes)
    if reference.get("missing"):
        out["reason"] = f"reference results missing: {list(reference['missing'])}"
        return out
    try:
        plans = {seed: result["seeds"][str(seed)]["plan"] for seed in seeds}
        values = {seed: list(plan["episodes"][metric]) for seed, plan in plans.items()}
        starts = {seed: list(plan["start"]["episodes"][metric]) for seed, plan in plans.items()}
        references = {seed: reference["seeds"][str(seed)] for seed in seeds}
        reference_values = {seed: list(ref["episodes"][metric]) for seed, ref in references.items()}
    except (KeyError, TypeError) as error:
        out["reason"] = f"missing result: {error!r}"
        return out
    sizes = {len(v) for group in (values, starts, reference_values) for v in group.values()}
    if len(sizes) != 1 or 0 in sizes:
        out["reason"] = f"different numbers of start/goal pairs: {sorted(sizes)}"
        return out
    out["num_pairs"] = sizes.pop()
    expected_sha = reference.get("pairs_sha256")
    for seed in seeds:
        plan = plans[seed]
        if plan.get("pairs") != "reused" or not expected_sha or plan.get("pairs_sha256") != expected_sha:
            out["reason"] = (f"seed {seed}: the plan did not use the reference's pair file (pairs {plan.get('pairs')!r}, "
                             f"sha256 {plan.get('pairs_sha256')!r}, reference {expected_sha!r})")
            return out
    differences = {}
    for seed in seeds:
        mine, theirs = plans[seed].get("protocol"), references[seed].get("protocol")
        if not isinstance(mine, dict) or not isinstance(theirs, dict):
            out["reason"] = f"seed {seed}: the planning protocol is not recorded in this run's or the reference's plan result"
            return out
        found = protocol_differences(mine, theirs)
        found = [path for path in found if not any(path == a or path.startswith(a + ".") for a in allowed)]
        if found:
            differences[str(seed)] = found
    if differences:
        out["protocol_differences"] = differences
        out["reason"] = f"the planning protocol differs from the reference's: {differences}"
        return out
    try:
        for seed in seeds:
            value, ref_value = _mean(values[seed]), _mean(reference_values[seed])
            out["seeds"][str(seed)] = {
                "value": value, "reference": ref_value, "start": _mean(starts[seed]), "gain": value - ref_value,
                "passed": value - ref_value >= margin - TOLERANCE,
            }
    except (TypeError, ValueError) as error:
        out["seeds"] = {}
        out["reason"] = f"unusable result: {error!r}"
        return out
    if smoke:
        out["reason"] = "smoke run"
        return out
    out["status"] = MET if all(entry["passed"] for entry in out["seeds"].values()) else NOT_MET
    return out


def judge(criteria: Dict[str, Any], datasets: Dict[str, Any], seeds: List[int], smoke: bool,
          reference: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``reference`` (``experiment.load_reference``) is used by the rule ``gain_over_reference`` only."""
    out = {}
    for name, criterion in criteria.items():
        result = datasets.get(name) or {}
        if criterion.get("rule") == "paired_difference":
            out[name] = judge_paired(criterion, result, seeds, smoke)
        elif criterion.get("rule") == "gain_over_reference":
            out[name] = judge_reference(criterion, result, seeds, smoke, ((reference or {}).get("datasets") or {}).get(name))
        else:
            out[name] = judge_benchmark(criterion, result, seeds, smoke)
    return out
