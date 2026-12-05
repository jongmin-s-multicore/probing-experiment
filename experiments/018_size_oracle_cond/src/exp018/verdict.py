"""Verdict function of hypotheses.md 018. Pure python/numpy. Reads every number from config `criteria` (sd_N and mixed_unchanged_rel_tol must be pinned by a human first);
returns the criterion truth values only. `interpretation` is always None.
Input: arms = {"N": {seed: {"main": E12_9, ...}}, "O": {seed: {"main": ..., "mixed": ..., "fixed": ...}}}  (E12_9 = equal-weight mean over the 9 sizes)."""
from __future__ import annotations

import math

import numpy as np


def _mean(xs):
    return float(np.mean(list(xs)))


def verdict(arms, crit):
    out = {"interpretation": None, "criteria_config": {k: crit.get(k) for k in ("delta_rel", "delta_sd_mult", "sd_N", "n_seeds_required", "mixed_unchanged_rel_tol")}}
    N, O = arms.get("N", {}), arms.get("O", {})
    out["n_seeds"] = {"N": len(N), "O": len(O)}
    reasons = []
    if len(N) < int(crit["n_seeds_required"]) or len(O) < int(crit["n_seeds_required"]):
        reasons.append("fewer than n_seeds_required=%s seeds per arm (N %d, O %d)" % (crit["n_seeds_required"], len(N), len(O)))
    sd = crit.get("sd_N")
    if sd is None:
        reasons.append("criteria.sd_N is null (a human pins it from results/stage0_g.json before the main-run results are read)")
    if any("main" not in v for v in list(N.values()) + list(O.values())) or any("mixed" not in v for v in O.values()):
        reasons.append("missing main/mixed values")
    if reasons:
        out.update({"status": "not_evaluable", "reasons": reasons, "criterion_met": None})
        return out
    n_main = {s: v["main"] for s, v in N.items()}
    o_main = {s: v["main"] for s, v in O.items()}
    o_mixed = {s: v["mixed"] for s, v in O.items()}
    eN, eO, eM = _mean(n_main.values()), _mean(o_main.values()), _mean(o_mixed.values())
    delta = eO - eN
    thr_rel, thr_sd = float(crit["delta_rel"]) * eN, float(crit["delta_sd_mult"]) * float(sd)
    thr = max(thr_rel, thr_sd)
    n_min = min(n_main.values())
    c1 = bool(delta <= -thr)
    per_seed = {s: bool(v < n_min) for s, v in o_main.items()}
    c2 = bool(all(per_seed.values()))
    c3 = bool(eM >= eN)
    met = c1 and c2 and c3
    out.update({"status": "evaluated", "E12_N_mean": eN, "E12_O_mean": eO, "E12_O_mixed_mean": eM, "delta_E12": delta,
                "threshold": thr, "threshold_rel_part": thr_rel, "threshold_sd_part": thr_sd, "sd_N": float(sd),
                "N_seed_min": n_min, "N_seed_max": max(n_main.values()), "N_seed_values": n_main, "O_seed_values": o_main, "O_mixed_seed_values": o_mixed,
                "c1_delta_le_minus_threshold": c1, "c2_every_O_seed_below_N_range": c2, "c2_per_seed": per_seed, "c3_mixed_ge_N_mean": c3,
                "criterion_met": met})
    if not met:
        tol = crit.get("mixed_unchanged_rel_tol")
        if tol is None:
            out["falsification_split"] = {"status": "not_evaluable", "reason": "criteria.mixed_unchanged_rel_tol is null (human pins it)"}
        else:
            rel = abs(eM - eO) / abs(eO) if eO else math.inf
            out["falsification_split"] = {"status": "evaluated", "mixed_vs_O_main_rel_change": rel, "label": "condition_ignored" if rel <= float(tol) else "read_but_no_gain"}
    return out
