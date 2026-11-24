"""Mechanical verdicts (criterion_met / criterion_not_met / not_evaluable) for H020-a and H020-b, a descriptive label per level for H020-c, and the pre-registered outcome-table
branch labels. Pure python/numpy. All thresholds are read from config `criteria` / `verdict_impl`. `interpretation` is always None.
Inputs are compact dicts produced by analyze.py (see the functions' docstrings). pilot gating is done by the caller (analyze.finalize)."""
from __future__ import annotations

import math

import numpy as np

MET, NOT_MET, NA = "criterion_met", "criterion_not_met", "not_evaluable"


def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def h020a(valid, per_seed, crit, seeds_required=3):
    """valid: list of counted readout names (RD/RP/RK) that passed C1-C3 in all seeds of condition (a).
    per_seed: {seed: {readout: {"drop": S1-S12 point, "ci_lo": lower bound of its episode-cluster bootstrap CI}}} for condition (a), primary mode.
    Met = every valid readout, every seed: drop >= slope_drop_min AND ci_lo > 0. Fewer than min_valid_readouts valid readouts -> not_evaluable."""
    out = {"interpretation": None, "valid_readouts": list(valid), "n_valid": len(valid), "threshold": crit["slope_drop_min"], "per_seed": {}}
    reasons = []
    if len(valid) < int(crit["min_valid_readouts"]):
        reasons.append("fewer than %d valid readouts (%d)" % (crit["min_valid_readouts"], len(valid)))
    if len(per_seed) < seeds_required:
        reasons.append("fewer than %d seeds (%d)" % (seeds_required, len(per_seed)))
    if reasons:
        out.update({"status": NA, "reasons": reasons, "criterion_met": None})
        return out
    ok_all = True
    for s, d in sorted(per_seed.items()):
        out["per_seed"][str(s)] = {}
        for r in valid:
            v = d.get(r)
            if v is None or not _fin(v.get("drop")) or not _fin(v.get("ci_lo")):
                out.update({"status": NA, "reasons": ["missing/NaN drop or CI for %s seed %s" % (r, s)], "criterion_met": None})
                return out
            ok = bool(v["drop"] >= crit["slope_drop_min"] and v["ci_lo"] > 0)
            out["per_seed"][str(s)][r] = {"drop": v["drop"], "ci_lo": v["ci_lo"], "ok": ok}
            ok_all &= ok
    out.update({"status": MET if ok_all else NOT_MET, "reasons": [], "criterion_met": bool(ok_all)})
    return out


def h020b(valid, per_seed, seeds_required=3):
    """RP and RK must both be valid. per_seed: {seed: {readout: {"large_D1": {"mean","lo"}, "large_D3": ..., "small_D": ..., "matched": {"large_D1": {"mean_diff","lo"}, ...}}}}
    (episode-cluster bootstrap CI lower bounds; D1 = Q_R1 - Q_R2, D3 = Q_R3 - Q_R2 for a200+a248; D = Q_R2' - Q_R3 for a026+a040; matched = OOD D minus the ind-control D with a fake
    boundary of the same nominal ratios). Met = for RP and RK, every seed, the three original lower bounds > 0 AND the three matched-difference lower bounds > 0 (user-approved 2026-11-24).
    `original_criterion_only` is the outcome of the original rule without the control. A missing/NaN control makes the verdict not_evaluable."""
    need = ["RP", "RK"]
    keys = ("large_D1", "large_D3", "small_D")
    out = {"interpretation": None, "valid_readouts": list(valid), "required_readouts": need, "per_seed": {}, "original_criterion_only": {"status": NA, "reasons": []}}
    reasons = []
    if not all(r in valid for r in need):
        reasons.append("RP and RK must both be valid readouts (valid: %s)" % (list(valid),))
    if len(per_seed) < seeds_required:
        reasons.append("fewer than %d seeds (%d)" % (seeds_required, len(per_seed)))
    if reasons:
        out.update({"status": NA, "reasons": reasons, "criterion_met": None})
        out["original_criterion_only"] = {"status": NA, "reasons": list(reasons)}
        return out
    orig_ok, new_ok = True, True
    orig_na, ctrl_na = [], []
    for s, d in sorted(per_seed.items()):
        out["per_seed"][str(s)] = {}
        for r in need:
            v = d.get(r)
            parts = {}
            for key in keys:
                p = None if v is None else v.get(key)
                m = None if v is None else (v.get("matched") or {}).get(key)
                if p is None or not _fin(p.get("lo")):
                    orig_na.append("missing/NaN %s for %s seed %s" % (key, r, s))
                    continue
                parts[key] = {"mean": p["mean"], "lo": p["lo"], "ok": bool(p["lo"] > 0)}
                orig_ok &= parts[key]["ok"]
                if m is None or not _fin(m.get("lo")):
                    ctrl_na.append("missing/NaN ind-control matched difference %s for %s seed %s" % (key, r, s))
                    continue
                parts[key]["matched_mean_diff"], parts[key]["matched_lo"] = m["mean_diff"], m["lo"]
                parts[key]["matched_ok"] = bool(m["lo"] > 0)
                new_ok &= parts[key]["ok"] and parts[key]["matched_ok"]
            out["per_seed"][str(s)][r] = parts
    if orig_na:
        out["original_criterion_only"] = {"status": NA, "reasons": orig_na}
        out.update({"status": NA, "reasons": orig_na, "criterion_met": None})
        return out
    out["original_criterion_only"] = {"status": MET if orig_ok else NOT_MET, "reasons": []}
    if ctrl_na:
        out.update({"status": NA, "reasons": ctrl_na, "criterion_met": None})
        return out
    out.update({"status": MET if new_ok else NOT_MET, "reasons": [], "criterion_met": bool(new_ok)})
    return out


def h020c_label(ratio, real_ratio, band):
    """Descriptive label of A/A_ind at k=12 for one level. ratio = predicted area / predicted ind area, real_ratio = real area / real ind area (both level means at k=12).
    reference (the ind level), converged_to_ID (ratio in band), overshoot (beyond ID on the other side), compressed (between the real ratio and the band), no_compression (not closer to 1 than the real ratio), na."""
    if not (_fin(ratio) and _fin(real_ratio)):
        return "na"
    lo, hi = band
    if lo <= ratio <= hi:
        return "converged_to_ID"
    if real_ratio > hi:                      # big cloth
        if ratio < lo:
            return "overshoot"
        return "compressed" if ratio <= real_ratio else "no_compression"
    if real_ratio < lo:                      # small cloth
        if ratio > hi:
            return "overshoot"
        return "compressed" if ratio >= real_ratio else "no_compression"
    return "na"                               # real ratio inside the band (e.g. ind itself): reference, handled by the caller


def outcome_branches(n_valid, min_valid, ha, hb, drop_ok, rd_c3_fail):
    """Pre-registered outcome table (design doc 3) as non-exclusive mechanical labels.
    drop_ok: {RD/RP/RK: bool} = the readout satisfies the H020-a drop criterion in every seed of (a) (validity ignored); rd_c3_fail: RD failed C3 in some seed of (a).
    Labels: B5_unresolved_valid_lt_2, B1_valid_ge2_a_and_b_hold, B4_a_holds_b_not, B4x_a_holds_b_not_evaluable, B2_only_RD_drops, B3_RP_RK_drop_RD_fails_C3. Primary = first match in the order B5, B1, B4, B4x, B2, B3."""
    m = []
    if n_valid < min_valid:
        m.append("B5_unresolved_valid_lt_2")
    if n_valid >= min_valid and ha["status"] == MET and hb["status"] == MET:
        m.append("B1_valid_ge2_a_and_b_hold")
    if ha["status"] == MET and hb["status"] == NOT_MET:
        m.append("B4_a_holds_b_not")
    if ha["status"] == MET and hb["status"] == NA and n_valid >= min_valid:
        m.append("B4x_a_holds_b_not_evaluable")
    if drop_ok.get("RD") and not drop_ok.get("RP") and not drop_ok.get("RK"):
        m.append("B2_only_RD_drops")
    if drop_ok.get("RP") and drop_ok.get("RK") and rd_c3_fail:
        m.append("B3_RP_RK_drop_RD_fails_C3")
    return {"matched": m, "primary": (m[0] if m else "no_branch_matched"), "interpretation": None}
