"""Reference values of 020's C3 (rel_change per condition, seed, readout, level/k) for the reproduction check. Built from 020 results.json (READ ONLY) by `run.py mkref`; the file data/ref020_c3.json goes into the code bundle
(020 results*.json are not bundled). Also keeps 020's prep summary (tau, patch counts, bank statistics) and the sha256 of 020's cov.npy when a copy is given, for comparison with this experiment's own prep."""
from __future__ import annotations

from pathlib import Path

from . import base as B

READOUT_KEYS = ["rd", "rp_all9", "rp_ind", "rk"]


def build_ref(res020_path, cov020_path=None):
    res020_path = Path(res020_path)
    r = B.read_json(res020_path)
    c3 = {}
    for cond, bys in r["models"].items():
        c3[cond] = {}
        for s, d in bys.items():
            c3[cond][s] = {}
            for ro in READOUT_KEYS:
                cc = d["calibration"][ro]["c3"]
                c3[cond][s][ro] = {cell: {"rel_change": v["rel_change"], "n_items": v["n_items"], "status": v["status"]} for cell, v in cc.items()}
    out = {"source_path": str(res020_path), "source_sha256": B.sha256_file(res020_path), "source_status": r.get("status"), "c3": c3,
           "prep020": {"rp": r["prep_meta"]["rp"], "rk": r["prep_meta"]["rk"], "source_sets": r["prep_meta"]["source_sets"]}}
    if cov020_path and Path(cov020_path).exists():
        out["cov020_sha256"] = B.sha256_file(cov020_path)
    return out


def check_reproduction(full_rel, ref, tol):
    """full_rel: {(cond, seed, readout_key, 'level/kN'): (rel_change or None, n_items)} from the `full` arm. ref: build_ref output. Every key of ref (all conditions, seeds, 4 readouts, 8 cells) must be present.
    Returns dict: status ('pass' | 'fail'), n_cells, n_fail, max_abs_diff, failures (list, first 50), missing (list)."""
    fails, missing, mx, n = [], [], 0.0, 0
    for cond, bys in ref["c3"].items():
        for s, ros in bys.items():
            for ro, cells in ros.items():
                for cell, v in cells.items():
                    n += 1
                    key = (cond, int(s), ro, cell)
                    got = full_rel.get(key)
                    if got is None or got[0] is None or v["rel_change"] is None:
                        missing.append(list(map(str, key)))
                        continue
                    d = abs(got[0] - v["rel_change"])
                    mx = max(mx, d)
                    if d > tol or got[1] != v["n_items"]:
                        fails.append({"key": list(map(str, key)), "full": got[0], "ref": v["rel_change"], "abs_diff": d, "n_items": [got[1], v["n_items"]]})
    ok = (not fails) and (not missing) and n > 0
    return {"status": "pass" if ok else "fail", "tol": tol, "n_cells": n, "n_fail": len(fails), "n_missing": len(missing), "max_abs_diff": mx, "failures": fails[:50], "missing": missing[:50]}
