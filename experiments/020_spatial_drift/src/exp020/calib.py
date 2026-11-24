"""Calibration inputs with KNOWN answers (numpy only).
C2 transplant: erase = replace the cloth patches of the outer region R2 (real cloth outside the approximate ID boundary, big cloth) by background tokens at the SAME patch position
               taken from other episodes of the same fold at the same frame (cover == 0 there); fill = replace non-cloth patches of R2' (inside the ID boundary, small cloth) by
               cloth tokens (donor cover >= fill_donor_cov_min, donor level area ratio >= fill_donor_min_ratio). Known change dA_true = 256 * sum(donor cover - own cover) over replaced patches.
C3 noise: add the open-loop error (zhat_k - z_k) of an ind episode at the same k to the real tokens; the true area is unchanged.
Donors are test episodes of the SAME fold as the item, never the item itself; the readouts' source episodes are the OTHER fold, so donors are not in a readout's source set."""
from __future__ import annotations

import numpy as np

from .base import PATCH_AREA_PX
from . import metrics as MT


def plan_transplant(region, cand_ok, rng):
    """region (196,) bool patches to replace; cand_ok (nc,196) bool: candidate donor c can donate at patch p.
    -> donor (196,) int (-1 none), replaced (196,) bool = region & has a donor. Donor chosen uniformly at random among the eligible ones."""
    nc = cand_ok.shape[0]
    if nc == 0:
        return np.full(region.shape, -1), np.zeros_like(region, dtype=bool)
    perm = rng.permutation(nc)
    ok = cand_ok[perm]
    has = ok.any(0)
    first = ok.argmax(0)
    donor = np.where(has, perm[first], -1)
    return donor, region & has


def build_transplant(tok_item, cov_item, ratio, kind, cand_tok, cand_cov, theta, donor_cov_min, rng):
    """One item. tok_item (196,D), cov_item (196,), cand_tok (nc,196,D), cand_cov (nc,196). kind 'erase' | 'fill'.
    -> dict z_mod (196,D), dA_true (px), n_replaced, n_region."""
    labels = MT.region_labels(cov_item, ratio, theta)
    if kind == "erase":
        region, cand_ok = labels == 1, (cand_cov <= 0.0)
    elif kind == "fill":
        region, cand_ok = labels == 2, (cand_cov >= donor_cov_min)
    else:
        raise ValueError(kind)
    donor, rep = plan_transplant(region, cand_ok, rng)
    z = np.array(tok_item, dtype=np.float32, copy=True)
    pidx = np.where(rep)[0]
    if len(pidx):
        z[pidx] = cand_tok[donor[pidx], pidx]
        after = cand_cov[donor[pidx], pidx].astype(np.float64)
        before = np.asarray(cov_item, np.float64)[pidx]
        dA = PATCH_AREA_PX * float((after - before).sum())
    else:
        dA = 0.0
    return {"z_mod": z, "dA_true": dA, "n_replaced": int(rep.sum()), "n_region": int(region.sum())}


def build_cal_set(items, get_tok, get_cov, cand_eps_of, ratio_of, err_bank, theta, donor_cov_min, seed):
    """items: list of dicts {ep, level, k, kind, fold}. get_tok(ep,k)->(196,D) , get_cov(ep,k)->(196,) for ANY cache episode index.
    cand_eps_of(item) -> candidate donor episode indices (same fold, not the item; for fill the caller keeps only levels with ratio >= fill_donor_min_ratio).
    err_bank (n_err,12,196,D) float32 numpy or None (C3 skipped). Returns dict of arrays:
    z_base (n,196,D), z_c2 (n,196,D), z_c3 (n,196,D) or None, dA_true (n,), n_replaced (n,), n_region (n,), err_ep (n,) int."""
    rng = np.random.RandomState(seed)
    zb, z2, z3, dA, nr, ng, ee = [], [], [], [], [], [], []
    for it in items:
        tok, cov = np.asarray(get_tok(it["ep"], it["k"]), np.float32), np.asarray(get_cov(it["ep"], it["k"]), np.float32)
        cands = list(cand_eps_of(it))
        ct = np.stack([np.asarray(get_tok(c, it["k"]), np.float32) for c in cands]) if cands else np.zeros((0,) + tok.shape, np.float32)
        cc = np.stack([np.asarray(get_cov(c, it["k"]), np.float32) for c in cands]) if cands else np.zeros((0,) + cov.shape)
        r = build_transplant(tok, cov, ratio_of(it), it["kind"], ct, cc, theta, donor_cov_min, rng)
        zb.append(tok)
        z2.append(r["z_mod"])
        dA.append(r["dA_true"])
        nr.append(r["n_replaced"])
        ng.append(r["n_region"])
        if err_bank is not None:
            j = int(rng.randint(0, err_bank.shape[0]))
            ee.append(j)
            z3.append(tok + err_bank[j, it["k"] - 1])
    return {"z_base": np.stack(zb), "z_c2": np.stack(z2), "z_c3": (np.stack(z3) if z3 else None), "dA_true": np.array(dA), "n_replaced": np.array(nr),
            "n_region": np.array(ng), "err_ep": np.array(ee, dtype=np.int64)}


def evaluate_cal(A0, A_c2, A_c3, dA_true, meta_level, meta_k, crit, level_names):
    """From the per-item readout areas of ONE readout compute the C2 and C3 verdicts. meta_level (n,) str level of each item, meta_k (n,) int.
    C2 per level in level_names (ratio of summed read change to summed known change in c2_band), C3 per (level, k) (|rel change| <= c3_tol). Pass = all."""
    A0, A_c2, dA_true = np.asarray(A0, float), np.asarray(A_c2, float), np.asarray(dA_true, float)
    meta_level, meta_k = np.asarray(meta_level), np.asarray(meta_k)
    c2, c3 = {}, {}
    for lv in level_names:
        m = meta_level == lv
        c2[lv] = MT.c2_eval((A_c2 - A0)[m], dA_true[m], crit["c2_band"])
        if A_c3 is not None:
            for k in sorted(set(meta_k[m].tolist())):
                mk = m & (meta_k == k)
                c3["%s/k%d" % (lv, k)] = MT.c3_eval(np.asarray(A_c3, float)[mk], A0[mk], crit["c3_tol"])
    return {"c2": c2, "c3": c3, "c2_pass": bool(c2 and all(v["pass"] for v in c2.values())), "c3_pass": bool(c3 and all(v["pass"] for v in c3.values()))}
