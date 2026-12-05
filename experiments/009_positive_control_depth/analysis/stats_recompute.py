"""Independent recomputation for 009 (stats view). numpy only; run with ~/miniconda3/envs/lab07/bin/python.
Reads results/depth_r2_009.csv, results.json, 004 results/depth_r2.csv. Writes analysis/stats_recompute_out.txt (stdout copy) and stats_tables.json."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; E4 = R.parent / "004_depth_truncation"
THR = 0.2; SPL = ["train", "interp", "extrap"]
def first_drop(ds, vs, thr=THR):
    rm = None
    for d, v in sorted(zip(ds, vs)):
        if not np.isfinite(v): continue
        if rm is not None and (rm - v) >= thr - 1e-12: return d
        rm = v if rm is None else max(rm, v)
    return None
with open(R / "results/depth_r2_009.csv", encoding="utf-8") as _f:
    rows = list(csv.DictReader(_f))
with open(R / "results.json", encoding="utf-8") as _f:
    res = json.load(_f)
with open(E4 / "results/depth_r2.csv", encoding="utf-8") as _f:
    r4 = list(csv.DictReader(_f))
def sel(rs, **kw): return [r for r in rs if all(str(r[k]) == str(v) for k, v in kw.items())]
P = dict(module="predictor", probe="linear", fit="new", control="real", timepoint="late", level="ALL")
base = [r for r in rows if r["alpha"] == "0.0"]
def curve_ps(rs, ts, split, metric="r2"):
    """{depth: np.array over probe seeds 0..4}"""
    out = {}
    for r in sel(rs, train_seed=ts, split=split, **P):
        out.setdefault(int(r["depth"]), {})[int(r["seed"])] = float(r[metric])
    return {d: np.array([v[s] for s in sorted(v)]) for d, v in out.items()}
def unit_rows(m): return [r for r in rows if r["m_int"] == str(m) and r["alpha"] == "1.0"]
def combined(m, ts, split, metric="r2"):
    b = curve_ps(base, ts, split, metric); u = curve_ps(unit_rows(m), ts, split, metric)
    return {d: (b[d] if d < m else u[d]) for d in range(7)}, b
out = {}
print("== (1) verdict recompute ==")
ok = True
for m in range(1, 7):
    mst = {}
    for ts in range(3):
        per = {}
        for s in SPL:
            c, _ = combined(m, ts, s)
            per[s] = first_drop(list(range(7)), [c[d].mean() for d in range(7)])
        vs = [v for v in per.values() if v is not None]
        mst[ts] = min(vs) if vs else None
        j = res["blocks"][str(m)]["strengths"]["1"][str(ts)]
        same = (j["m_star"] == mst[ts]) and all(j["m_star_by_split"][s] == per[s] for s in SPL)
        ok &= same
        print(f"m_int={m} ts={ts} m*={mst[ts]} by_split={per} matches_json={same}")
    n = sum(1 for v in mst.values() if v is not None and v <= m + 1)
    print(f"  block {m}: detected {n}/3 json={res['blocks'][str(m)]['verdict']['status']}")
print("all m* match results.json:", ok)
print("\n== (1b) aux A/B recompute (m* by split) ==")
rnd = {ts: sel(r4, train_seed=ts, module="predictor", probe="linear", fit="new", control="random_init", timepoint="late", level="ALL") for ts in range(3)}
rn = lambda ts, s: {d: np.mean([float(r["r2"]) for r in rnd[ts] if r["split"] == s and int(r["depth"]) == d]) for d in range(7)}
for m in range(1, 7):
    for ts in range(3):
        per = {}
        for s in SPL:
            c, _ = combined(m, ts, s); rr = rn(ts, s)
            per[s] = first_drop(list(range(7)), [c[d].mean() - rr[d] for d in range(7)])
        j = res["blocks"][str(m)]["strengths"]["1"][str(ts)]["aux_A_delta_vs_random_init"]
        print(f"A m={m} ts={ts} recomputed={per} json={j['m_star_by_split']} {j['status']}")
# B: common-variance r2 curve from json (r2_common) check vs own recompute from level rows
import yaml  # may be missing

LAB = {"a026": 0.259, "a040": 0.399, "a060": 0.599, "a080": 0.801, "ind": 1.0, "a125": 1.249, "a160": 1.6, "a200": 2.0, "a248": 2.479}  # 002 config data_impl.area_ratio
lvsplit = {}
for r in rows:
    if r["level"] != "ALL": lvsplit[r["level"]] = r["split"]
def var_of(levels):
    y = np.array([math.log(LAB[l]) for l in levels]); return float(((y - y.mean()) ** 2).mean())  # equal n (100/level)
VS = {s: var_of([l for l, sp in lvsplit.items() if sp == s]) for s in SPL}
VA = var_of([l for l, sp in lvsplit.items() if sp in SPL])
print("\nlabel variance by split (equal n=100/level):", VS, "Var_all(9 levels) =", VA, "json var_all =", res["blocks"]["1"]["strengths"]["1"]["0"]["aux_B_common_variance_r2"]["var_all"])
print("ratio Var_all/Var_split:", {s: VA / VS[s] for s in SPL})

print("\n== B recompute r2_common ==")
mxdiff = 0
for m in range(1, 7):
    for ts in range(3):
        j = res["blocks"][str(m)]["strengths"]["1"][str(ts)]["aux_B_common_variance_r2"]
        per = {}
        for s in SPL:
            c, _ = combined(m, ts, s)
            r2c = [1 - (1 - c[d].mean()) * VS[s] / VA for d in range(7)]
            per[s] = first_drop(list(range(7)), r2c)
            for d in range(7):
                mxdiff = max(mxdiff, abs(r2c[d] - j["curves"][s][str(d)]["r2_common"]))
        print(f"B m={m} ts={ts} recomputed={per} json={j['m_star_by_split']}")
print("max |r2_common recomputed - json| =", mxdiff)

print("\n== (2) erasure effect at depth m_int ==")
tab = {}
for m in range(1, 7):
    for ts in range(3):
        for s in SPL:
            c, b = combined(m, ts, s)
            prev = max(c[d].mean() for d in range(m))
            drop_base = b[m].mean() - c[m].mean()
            dr_ps = np.array([max(c[d][i] for d in range(m)) for i in range(5)]) - c[m]
            tab[(m, ts, s)] = dict(r2_int=c[m].mean(), r2_base=b[m].mean(), drop_base=drop_base, drop_run=prev - c[m].mean(), sd_ps_r2=c[m].std(ddof=1), min_ps_drop=dr_ps.min())
print("m ts split  r2_int  r2_base drop_vs_base drop_vs_runmax margin_to_0.2 sd_probeseed(r2_int) min_over_probeseeds(drop_runmax)")
for (m, ts, s), v in tab.items():
    print(f"{m} {ts} {s:6s} {v['r2_int']:.4f} {v['r2_base']:.4f} {v['drop_base']:.4f} {v['drop_run']:.4f} {v['drop_run']-THR:+.4f} {v['sd_ps_r2']:.5f} {v['min_ps_drop']:.4f}")
mx = []
for m in range(1, 7):
    for ts in range(3):
        d = [tab[(m, ts, s)]["drop_run"] for s in SPL]; mx.append(max(d))
        print(m, ts, "max-split drop %.4f (split %s) margin %+.4f ; n splits >=0.2: %d" % (max(d), SPL[int(np.argmax(d))], max(d) - THR, sum(x >= THR for x in d)))
print("max-split drop: min %.4f mean %.4f max %.4f" % (min(mx), np.mean(mx), max(mx)))
for s in SPL:
    v = np.array([tab[k]["drop_run"] for k in tab if k[2] == s]); print("drop_run", s, "min %.4f mean %.4f max %.4f" % (v.min(), v.mean(), v.max()))
print("per block mean over ts:")
for m in range(1, 7):
    print(m, "r2_int", {s: round(float(np.mean([tab[(m, ts, s)]["r2_int"] for ts in range(3)])), 4) for s in SPL}, "base", {s: round(float(np.mean([tab[(m, ts, s)]["r2_base"] for ts in range(3)])), 4) for s in SPL}, "drop_run", {s: round(float(np.mean([tab[(m, ts, s)]["drop_run"] for ts in range(3)])), 4) for s in SPL}, "sd_ts", {s: round(float(np.std([tab[(m, ts, s)]["drop_run"] for ts in range(3)], ddof=1)), 4) for s in SPL})
print("\nbaseline curve largest running-max drop (false-alarm margin vs 0.2):")
for ts in range(3):
    print(ts, {s: round(max(max(curve_ps(base, ts, s)[d].mean() for d in range(k)) - curve_ps(base, ts, s)[k].mean() for k in range(1, 7)), 4) for s in SPL})

print("\n== (3) recovery ==")
rec = {}
for m in range(1, 6):
    for s in SPL:
        for met in ("r2", "mae"):
            vals = {d: [] for d in range(m + 1, 7)}; bv = {d: [] for d in range(m + 1, 7)}
            for ts in range(3):
                c, b = combined(m, ts, s, met)
                for d in vals:
                    vals[d].append(c[d].mean() - c[m].mean()); bv[d].append(b[d].mean() - b[m].mean())
            rec[(m, s, met)] = ({d: float(np.mean(v)) for d, v in vals.items()}, {d: float(np.mean(v)) for d, v in bv.items()}, {d: float(np.std(v, ddof=1)) for d, v in vals.items()})
mxd = 0
for m in range(1, 6):
    for s in SPL:
        for d, v in rec[(m, s, "r2")][0].items():
            mxd = max(mxd, abs(v - res["blocks"][str(m)]["aux_recovery_r2_minus_r2_at_m_int"][s][str(d)]))
print("recomputed aux_recovery vs json max abs diff:", mxd)
for m in range(1, 6):
    for s in SPL:
        r = rec[(m, s, "r2")]; a = rec[(m, s, "mae")]
        print(f"m={m} {s:6s} dR2(d6-dm)={r[0][6]:+.4f} (sd_ts {r[2][6]:.4f}) dR2_common={r[0][6]*VS[s]/VA:+.4f} dMAE={a[0][6]:+.4f} (sd_ts {a[2][6]:.4f}) | baseline-gain dR2={r[1][6]:+.4f} dMAE={a[1][6]:+.4f}")
print("MAE at m (intervened), MAE at 6 (intervened), MAE at 6 baseline; mean ts")
for m in range(1, 6):
    row = {}
    for s in SPL:
        mae_m = np.mean([combined(m, ts, s, "mae")[0][m].mean() for ts in range(3)]); mae_6 = np.mean([combined(m, ts, s, "mae")[0][6].mean() for ts in range(3)]); mae_b6 = np.mean([curve_ps(base, ts, s, "mae")[6].mean() for ts in range(3)])
        row[s] = (round(float(mae_m), 4), round(float(mae_6), 4), round(float(mae_b6), 4))
    print(m, row)
print("fraction recovered at d=6: (int(6)-int(m)) / (base(6)-int(m)); int r2(6); base r2(6)")
for m in range(1, 6):
    print(m, {s: round(float(np.mean([(combined(m, ts, s)[0][6].mean() - combined(m, ts, s)[0][m].mean()) / (curve_ps(base, ts, s)[6].mean() - combined(m, ts, s)[0][m].mean()) for ts in range(3)])), 3) for s in SPL}, "r2_int(6)", {s: round(float(np.mean([combined(m, ts, s)[0][6].mean() for ts in range(3)])), 4) for s in SPL}, "r2_base(6)", {s: round(float(np.mean([curve_ps(base, ts, s)[6].mean() for ts in range(3)])), 4) for s in SPL})

print("\n== (4) baseline vs 004 rows ==")
key = lambda r: (r["train_seed"], r["depth"], r["level"], r["split"], r["seed"], r["timepoint"])
b4 = {key(r): r for r in r4 if r["module"] == "predictor" and r["probe"] == "linear" and r["fit"] == "new" and r["control"] == "real"}
bb = {key(r): r for r in base if r["probe"] == "linear"}
print("n 004 matching rows:", len(b4), " n 009 baseline rows:", len(bb), " key overlap:", len(set(b4) & set(bb)))
dr2 = [abs(float(b4[k]["r2"]) - float(bb[k]["r2"])) for k in bb if k in b4]; dmae = [abs(float(b4[k]["mae"]) - float(bb[k]["mae"])) for k in bb if k in b4]
print("max |dR2|", max(dr2), " max |dMAE|", max(dmae), " exactly equal r2:", sum(x == 0 for x in dr2), "of", len(dr2))
print("raw string equality of r2:", sum(b4[k]["r2"] == bb[k]["r2"] for k in bb if k in b4))
print("depth range per unit m:", {m: sorted(set(int(r["depth"]) for r in unit_rows(m))) for m in range(1, 7)})
d = res["diagnostics"]
tr = np.array([v["readout_std_ratio_after_over_fit_pre_train_heldout"] for v in d.values()]); te = np.array([v["readout_std_ratio_after_over_fit_pre_test"] for v in d.values()]); co = np.array([v["corr_readout_fit_episodes_pre"] for v in d.values()])
print("\ndiagnostics: n", len(d), " std ratio heldout-train min/max", tr.min(), tr.max(), " test", te.min(), te.max(), " corr_fit min/max", co.min(), co.max())
print("ratio test/heldout min,max", (te / tr).min(), (te / tr).max())
print("\nbaseline R2 d=6: train-seed sd and probe-seed sd")
for s in SPL:
    v = [curve_ps(base, ts, s)[6] for ts in range(3)]
    print(s, "mean", np.mean([x.mean() for x in v]), "sd_ts", np.std([x.mean() for x in v], ddof=1), "sd_probe", np.mean([x.std(ddof=1) for x in v]))
