"""Independent recomputation for 010 stats review (reviewer: analyst-stats). Reads results only; writes to analysis/. Run: ~/miniconda3/envs/lab07/bin/python analysis/stats_recompute.py"""
import collections
import csv
import json
import math
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
EXP = str(EXP_DIR)
with open(EXP_DIR / "results.json", encoding="utf-8") as _f:
    R = json.load(_f)["analysis"]
T95 = {1: 6.314, 2: 2.920}
# ---------- 1. TOST / pairwise from ib_scores.csv
with open(EXP_DIR / "results" / "ib_scores.csv", encoding="utf-8") as _f:
    rows = list(csv.DictReader(_f))
U = collections.defaultdict(dict)  # key -> {(ts,hs): score}
RAW = collections.defaultdict(dict)
for r in rows:
    k = (r["layer"], r["model"], r["metric"], r["pair_group"])
    U[k][(int(r["task_seed"]), int(r["seed"]))] = float(r["score"]); RAW[k][(int(r["task_seed"]), int(r["seed"]))] = float(r["raw"])
TS = [2000, 2001, 2002]; HS = range(5)
def tsmean(k):
    return np.array([np.mean([U[k][(t, h)] for h in HS]) for t in TS])
def tost(d, delta=0.05):
    d = np.asarray(d); n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / math.sqrt(n); tc = T95[n - 1]
    lo, hi = m - tc * se, m + tc * se
    st = "supported" if (lo > -delta and hi < delta) else "refuted" if (lo > delta or hi < -delta) else "inconclusive"
    return dict(mean=m, sd=sd, se=se, lo=lo, hi=hi, st=st)
maxdiff = 0; mism = []
out = {}
for lay, mod in [("enc_k12", "ours"), ("enc_k12", "random"), ("pred_out6", "ours"), ("pred_out6", "random")]:
    d = tsmean((lay, mod, "D-IB_area=", "all")) - tsmean((lay, mod, "D-IB_area≠", "all"))
    t = tost(d); j = R["H_f_tost"]["%s/%s" % (lay, mod)]
    for a, b in [(t["mean"], j["mean"]), (t["sd"], j["sd"]), (t["lo"], j["ci90"][0]), (t["hi"], j["ci90"][1])]: maxdiff = max(maxdiff, abs(a - b))
    if t["st"] != j["status"]: mism.append(("hf", lay, mod))
    out[(lay, mod)] = t
reps = [("enc_k12", "ours"), ("enc_k12", "random"), ("pred_out6", "ours"), ("pred_out6", "random")]
pw = {}
for p in R["pairwise_differences"]:
    ka = tuple(p["a"].split("/")) + (p["metric"], p["pair_group"]); kb = tuple(p["b"].split("/")) + (p["metric"], p["pair_group"])
    t = tost(tsmean(ka) - tsmean(kb))
    for a, b in [(t["mean"], p["mean"]), (t["sd"], p["sd"]), (t["lo"], p["ci90"][0]), (t["hi"], p["ci90"][1])]: maxdiff = max(maxdiff, abs(a - b))
    if t["st"] != p["status"]: mism.append(("pw", p["a"], p["b"], p["metric"], p["pair_group"]))
    pw[(p["a"], p["b"], p["metric"], p["pair_group"])] = t
print("csv->TOST max abs diff vs results.json:", maxdiff, "status mismatches:", mism, "n pairs", len(pw))
# ---------- 1b. metrics from predictions
def pairmask(lvl, q, ind, ood, se, qe, grp):
    n = len(lvl)
    m = ((lvl[:, None] == lvl[None, :]) == se)
    if qe is not None: m &= ((q[:, None] == q[None, :]) == qe)
    if grp == "ind": m &= ind[:, None] & ind[None, :]
    elif grp == "ood_any": m &= ood[:, None] | ood[None, :]
    elif grp == "ood_both": m &= ood[:, None] & ood[None, :]
    np.fill_diagonal(m, False); return m.astype(np.float64)
SPEC = {"R-IB": (True, None, False), "D-IB": (False, None, True), "D-IB_area=": (False, True, True), "D-IB_area≠": (False, False, True), "R-IB_fold": (True, False, False)}
def eqmean(Y, M):
    Y = Y.astype(np.float64); Z = 1 - Y
    return (((Y @ M) * Y).sum(1) + ((Z @ M) * Z).sum(1)) / M.sum()
recomputed = {}
for ts in TS:
    with np.load(EXP_DIR / "results" / ("tasks_ts%d.npz" % ts)) as z:
        lvl, q, ind, ood = z["lvl"], z["q"], z["is_ind"], z["is_ood"]
    for hs in HS:
        def P(l, m, _ts=ts, _hs=hs):
            with np.load(EXP_DIR / "results" / "predictions" / ("ts%d__%s__%s__seed%d.npz" % (_ts, l, m, _hs))) as pz:
                return pz["A"]
        base = {"area": P("base", "area"), "oracle": P("base", "oracle_mlp"), "oracle_linear": P("base", "oracle_linear")}
        n = lvl.shape[0]
        ys = {}
        for lay in ("enc_k12", "pred_out6"):
            ys[lay] = dict(base); ys[lay]["ours"] = P(lay, "ours"); ys[lay]["random"] = P(lay, "random")
            ys[lay]["noninf"] = (np.random.RandomState(6000 + hs).rand(base["area"].shape[0], n) < 0.5).astype(np.float32)
            ys[lay]["const"] = np.zeros_like(base["area"])
        for g in ("all", "ind", "ood_any", "ood_both"):
            for met, (se, qe, isd) in SPEC.items():
                M = pairmask(lvl, q, ind, ood, se, qe, g)
                raw = {}
                for mod in ys["enc_k12"]:
                    pass
                for lay in ys:
                    rw = {}
                    for mod, Y in ys[lay].items():
                        v = float(np.nanmean(eqmean(Y, M))); rw[mod] = 1 - v if isd else v
                    ref = rw["const"] if isd else rw["noninf"]
                    for mod in ("ours", "random", "area", "oracle", "oracle_linear", "noninf", "const"):
                        den = rw["oracle"] - ref
                        sc = float("nan") if abs(den) < 0.05 else (rw[mod] - ref) / den
                        recomputed[(ts, lay, mod, met, g, hs)] = (rw[mod], sc)
mr = ms = 0; cnt = 0; worst = None
for r in rows:
    k = (int(r["task_seed"]), r["layer"], r["model"], r["metric"], r["pair_group"], int(r["seed"]))
    raw, sc = recomputed[k]; dr = abs(raw - float(r["raw"])); ds = abs(sc - float(r["score"])) if not math.isnan(sc) else 0
    if dr > mr: mr = dr; worst = k
    ms = max(ms, ds); cnt += 1
print("preds->metrics: rows", cnt, "max|raw diff|", mr, "max|score diff|", ms, "worst raw", worst)
with open(EXP_DIR / "analysis" / "stats_recompute_check.json", "w", encoding="utf-8") as _f:
    json.dump({"csv_tost_maxdiff": maxdiff, "preds_raw_maxdiff": mr, "preds_score_maxdiff": ms, "rows": cnt}, _f)
