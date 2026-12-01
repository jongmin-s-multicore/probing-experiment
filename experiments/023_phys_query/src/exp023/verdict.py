"""Verdict of H023-a / b / c / e1 (design doc section 4). Pure numpy. Machine labels only; `interpretation` is always None.
Input Ek = {arm: {seed: {mode: (E,12) per-episode E_k}}} for arms N-ft, Q, Q-obj; rows_level (E,) level of every eval row (same row order for all runs).
Metric: level-equal mean (9 levels) of per-level episode means. Bootstrap: episodes resampled with replacement within each level (stratified), the SAME resampled rows for every arm,
seed and mode (paired, cluster = test episode). CI = percentile [2.5, 97.5]."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


class Boot:
    def __init__(self, rows_level, levels, n, seed):
        rl = np.asarray(rows_level)
        self.levels = list(levels)
        self.rows = [np.where(rl == l)[0] for l in self.levels]
        for l, r in zip(self.levels, self.rows):
            assert len(r), "no rows for level %s" % l
        rng = np.random.RandomState(int(seed))
        self.draw = [r[rng.randint(0, len(r), size=(int(n), len(r)))] for r in self.rows]      # (n, n_l) row ids
        self.n = int(n)

    def quantity(self, vec):
        """vec (E,) per-episode values -> array (1+n,): [point (level-equal mean), n bootstrap values]."""
        vec = np.asarray(vec, dtype=np.float64)
        pt = np.mean([vec[r].mean() for r in self.rows])
        bs = np.mean([vec[d].mean(1) for d in self.draw], axis=0)
        return np.concatenate([[pt], bs])


def ci(q, lo=2.5, hi=97.5):
    b = np.asarray(q)[1:]
    return [float(np.percentile(b, lo)), float(np.percentile(b, hi))]


def rule_rel(r_seed, r_pool_q, thr, n_req):
    """r_seed {seed: point value}, r_pool_q array(1+n). met: every seed r <= thr (+EPS) and pooled CI upper < 0."""
    per = {s: bool(v <= thr + EPS) for s, v in r_seed.items()}
    c = ci(r_pool_q)
    ok = len(per) >= n_req and all(per.values()) and c[1] < 0
    return {"per_seed_value": {s: float(v) for s, v in r_seed.items()}, "per_seed_pass": per, "n_seeds_pass": int(sum(per.values())), "pooled_point": float(r_pool_q[0]), "pooled_ci95": c,
            "pooled_ci_upper_lt_0": bool(c[1] < 0), "threshold": thr, "met": bool(ok)}


def verdict(Ek, rows_level, levels, crit, seeds=None):
    out = {"interpretation": None, "criteria_config": {k: crit[k] for k in ("a_rel", "b_gain_fraction", "b_within_fraction", "c_rel", "e1_rel", "n_seeds_required", "bootstrap")}}
    need = int(crit["n_seeds_required"])
    seeds = sorted(seeds if seeds is not None else Ek.get("N-ft", {}).keys())
    reasons = []
    for arm, modes in (("N-ft", ["main"]), ("Q", ["main", "swap_cross_level", "swap_within_level"]), ("Q-obj", ["main"])):
        have = [s for s in seeds if s in Ek.get(arm, {}) and all(m in Ek[arm][s] for m in modes)]
        if len(have) < need or len(have) != len(seeds):
            reasons.append("arm %s: %d of %d seeds complete (modes %s); %d required" % (arm, len(have), len(seeds), modes, need))
    if len(seeds) < need:
        reasons.append("fewer than %d seeds" % need)
    if reasons:
        out.update({"status": "not_evaluable", "reasons": reasons, "H023-a": None, "H023-b": None, "H023-c": None, "H023-e1": None, "labels": {}})
        return out
    bt = crit["bootstrap"]
    B = Boot(rows_level, levels, bt["n"], bt["seed"])

    def Q(arm, seed, mode, k):
        return B.quantity(np.asarray(Ek[arm][seed][mode])[:, k])

    def pooled(arm, mode, k):
        return np.mean([Q(arm, s, mode, k) for s in seeds], axis=0)

    res = {"status": "evaluated", "seeds": seeds, "interpretation": None}
    desc = {}
    for k, nm in ((11, "E12"), (0, "E1")):
        rq = {s: (Q("Q", s, "main", k)[0] - Q("N-ft", s, "main", k)[0]) / Q("N-ft", s, "main", k)[0] for s in seeds}
        rqo = {s: (Q("Q-obj", s, "main", k)[0] - Q("N-ft", s, "main", k)[0]) / Q("N-ft", s, "main", k)[0] for s in seeds}
        pN, pQ, pO = pooled("N-ft", "main", k), pooled("Q", "main", k), pooled("Q-obj", "main", k)
        rQ_pool, rO_pool = (pQ - pN) / pN, (pO - pN) / pN
        desc[nm] = {"r_Q_per_seed": {s: float(v) for s, v in rq.items()}, "r_Qobj_per_seed": {s: float(v) for s, v in rqo.items()},
                    "r_Q_pooled": float(rQ_pool[0]), "r_Q_pooled_ci95": ci(rQ_pool), "r_Qobj_pooled": float(rO_pool[0]), "r_Qobj_pooled_ci95": ci(rO_pool),
                    "E_N_ft_mean_over_seeds": float(pN[0]), "E_Q_mean_over_seeds": float(pQ[0]), "E_Qobj_mean_over_seeds": float(pO[0]),
                    "per_run_point": {a: {s: float(Q(a, s, "main", k)[0]) for s in seeds} for a in ("N-ft", "Q", "Q-obj")}}
        if nm == "E12":
            r12 = (rq, rqo, rQ_pool, rO_pool)
        else:
            r1 = (rq, rqo, rQ_pool, rO_pool)
    res["descriptive"] = desc
    # H023-a
    a = rule_rel(r12[0], r12[2], float(crit["a_rel"]), need)
    res["H023-a"] = a
    # H023-e1
    res["H023-e1"] = rule_rel(r1[0], r1[2], float(crit["e1_rel"]), need)
    # H023-b (only if a)
    k = 11
    gain = {s: Q("N-ft", s, "main", k)[0] - Q("Q", s, "main", k)[0] for s in seeds}
    inc_c = {s: Q("Q", s, "swap_cross_level", k)[0] - Q("Q", s, "main", k)[0] for s in seeds}
    inc_w = {s: Q("Q", s, "swap_within_level", k)[0] - Q("Q", s, "main", k)[0] for s in seeds}
    inc_c_pool = np.mean([Q("Q", s, "swap_cross_level", k) - Q("Q", s, "main", k) for s in seeds], axis=0)
    inc_w_pool = np.mean([Q("Q", s, "swap_within_level", k) - Q("Q", s, "main", k) for s in seeds], axis=0)
    fb, fw = float(crit["b_gain_fraction"]), float(crit["b_within_fraction"])
    cross_ok = {s: bool(inc_c[s] >= fb * gain[s] - EPS) for s in seeds}
    within_ok = {s: bool(inc_w[s] < fw * inc_c[s] - EPS) for s in seeds}
    cc = ci(inc_c_pool)
    b_met = bool(all(cross_ok.values()) and all(within_ok.values()) and cc[0] > 0)
    b = {"gain_E12_N_minus_Q": {s: float(v) for s, v in gain.items()}, "increase_cross_level": {s: float(v) for s, v in inc_c.items()},
         "increase_within_level": {s: float(v) for s, v in inc_w.items()}, "per_seed_cross_ge_fraction_of_gain": cross_ok, "per_seed_within_lt_fraction_of_cross": within_ok,
         "pooled_increase_cross": float(inc_c_pool[0]), "pooled_increase_cross_ci95": cc, "pooled_increase_within": float(inc_w_pool[0]), "pooled_increase_within_ci95": ci(inc_w_pool),
         "pooled_cross_ci_lower_gt_0": bool(cc[0] > 0), "met": b_met}
    res["H023-b"] = b if a["met"] else {"status": "not_evaluated_a_not_met", "descriptive": b, "met": None}
    # H023-c
    d_seed = {s: r12[1][s] - r12[0][s] for s in seeds}
    d_pool = r12[3] - r12[2]
    cd = ci(d_pool)
    per = {s: bool(v <= float(crit["c_rel"]) + EPS) for s, v in d_seed.items()}
    res["H023-c"] = {"per_seed_value": {s: float(v) for s, v in d_seed.items()}, "per_seed_pass": per, "n_seeds_pass": int(sum(per.values())), "pooled_point": float(d_pool[0]), "pooled_ci95": cd,
                     "pooled_ci_upper_lt_0": bool(cd[1] < 0), "threshold": float(crit["c_rel"]), "met": bool(all(per.values()) and cd[1] < 0)}
    lab = {"H023-a": "met" if a["met"] else "not_met", "H023-e1": "met" if res["H023-e1"]["met"] else "not_met", "H023-c": "met" if res["H023-c"]["met"] else "not_met"}
    lab["H023-b"] = "not_evaluated" if not a["met"] else ("met" if b_met else "not_met")
    lab["falsification_branch"] = "a_not_met" if not a["met"] else ("a_met_b_met" if b_met else "a_met_b_not_met")
    res["labels"] = lab
    out.update(res)
    return out
