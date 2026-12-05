"""010 stats review part 2: variance components, power, effect sizes, 005 repro, multiplicity, dependence, figures. Writes analysis/*.json|png"""
import collections
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP_DIR = Path(__file__).resolve().parents[1]
EXP = str(EXP_DIR.parent)
E = str(EXP_DIR)
OUT = str(EXP_DIR / "analysis")
with open(EXP_DIR / "results" / "ib_scores.csv", encoding="utf-8") as _f:
    rows = list(csv.DictReader(_f))
U = collections.defaultdict(dict)
for r in rows: U[(r["layer"], r["model"], r["metric"], r["pair_group"])][(int(r["task_seed"]), int(r["seed"]))] = float(r["score"])
TS = [2000, 2001, 2002]; HS = range(5)
def cells(k): return np.array([[U[k][(t, h)] for h in HS] for t in TS])  # 3x5
def dcells(lay, mod, g="all"): return cells((lay, mod, "D-IB_area=", g)) - cells((lay, mod, "D-IB_area≠", g))
def tq(p):  # t quantile df=2 closed form
    return (2 * p - 1) / math.sqrt(2 * p * (1 - p))
def p2(t): return 1 - abs(t) / math.sqrt(t * t + 2)  # two-sided p, df=2
res = {}
# ---- A variance components (one-way random effects, balanced 3x5)
def vc(C):
    mu_t = C.mean(1); sw2 = C.var(1, ddof=1).mean(); msb = 5 * mu_t.var(ddof=1)
    sb2 = (msb - sw2) / 5
    return dict(sd_unit=float(mu_t.std(ddof=1)), sd_within=float(math.sqrt(sw2)), sd_within_over_sqrt5=float(math.sqrt(sw2 / 5)), var_between_est=float(sb2), icc=float(sb2 / (sb2 + sw2)))
reps = [("enc_k12", "ours"), ("enc_k12", "random"), ("pred_out6", "ours"), ("pred_out6", "random")]
res["varcomp_d_area"] = {"%s/%s" % r: vc(dcells(*r)) for r in reps}
res["varcomp_R_IB_all"] = {"%s/%s" % r: vc(cells((r[0], r[1], "R-IB", "all"))) for r in reps}
res["varcomp_D_IB_all"] = {"%s/%s" % r: vc(cells((r[0], r[1], "D-IB", "all"))) for r in reps}
# ---- B power by Monte Carlo
rng = np.random.default_rng(0)
def tost_status(d, delta):
    n = d.shape[-1]; m = d.mean(-1); se = d.std(-1, ddof=1) / math.sqrt(n); tc = tq(0.95) if n == 3 else None
    return m, se
def power(mu, sd, n, delta=0.05, N=40000):
    from_t = {3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015, 8: 1.895, 10: 1.833, 15: 1.761}[n]
    d = rng.normal(mu, sd, (N, n)); m = d.mean(1); se = d.std(1, ddof=1) / math.sqrt(n)
    sup = ((m - from_t * se) > -delta) & ((m + from_t * se) < delta)
    ref = ((m + from_t * se) < -delta) | ((m - from_t * se) > delta)
    return float(sup.mean()), float(ref.mean())
P = {}
for sd in (0.005, 0.010, 0.012, 0.0227, 0.030):
    P["sd=%g" % sd] = {"mu=%g" % mu: power(mu, sd, 3)[0] for mu in (0, 0.01, 0.02, 0.03, 0.04)}
res["power_equiv_n3"] = P
res["max_sd_for_any_support_n3_mu0"] = 0.05 / (2.920 / math.sqrt(3))
res["max_abs_mean_for_support_given_sd"] = {"sd=%g" % sd: 0.05 - 2.920 * sd / math.sqrt(3) for sd in (0.005, 0.010, 0.012, 0.0227, 0.030)}
res["power_equiv_vs_n_sd0.0227_mu0"] = {n: power(0, 0.0227, n)[0] for n in (3, 4, 5, 6, 8, 10, 15)}
res["power_equiv_vs_n_sd0.0227_mu0.02"] = {n: power(0.02, 0.0227, n)[0] for n in (3, 4, 5, 6, 8, 10, 15)}
res["power_refute_n3_mu-0.088"] = {"sd=%g" % sd: power(-0.088, sd, 3)[1] for sd in (0.012, 0.0227, 0.04)}
res["power_refute_n3_mu-0.06"] = {"sd=%g" % sd: power(-0.06, sd, 3)[1] for sd in (0.012, 0.0227, 0.04)}
# sd uncertainty df=2: 90% CI of sigma from s: s*sqrt(2/chi2): chi2_{0.95,2}=5.991, chi2_{0.05,2}=0.1026
res["sd_ci90_factor_df2"] = [math.sqrt(2 / 5.991), math.sqrt(2 / 0.1026)]
# ---- C effect sizes vs baselines (all pair group): task-seed means
def tsm(k): return cells(k).mean(1)
eff = {}
for mod in ("ours", "random", "area", "oracle", "oracle_linear", "noninf", "const"):
    for lay in ("enc_k12", "pred_out6"):
        if mod in ("ours", "random"):
            d = dcells(lay, mod).mean(1)
        else:
            if lay == "enc_k12" and mod not in ("area", "oracle"): pass
            d = dcells(lay, mod).mean(1)
        eff["%s/%s" % (lay, mod)] = dict(mean=float(d.mean()), per_ts=[float(x) for x in d])
res["H_f_d_by_model"] = eff
res["H_f_d_ratio_to_area_gap"] = {k: eff[k]["mean"] / eff["pred_out6/area"]["mean"] for k in eff if k.split("/")[1] in ("ours", "random")}
res["delta_over_area_gap"] = 0.05 / abs(eff["pred_out6/area"]["mean"])
# scores of baselines for scale
sc = {}
for met in ("R-IB", "D-IB"):
    for mod in ("ours", "random", "area", "oracle", "oracle_linear", "noninf", "const"):
        for lay in ("enc_k12", "pred_out6"):
            if mod in ("ours", "random") or lay == "pred_out6":
                sc["%s|%s/%s" % (met, lay, mod)] = float(cells((lay, mod, met, "all")).mean())
res["scores_all"] = sc
# raw-scale: Delta in raw units for D-IB_area= / area!=: oracle raw
raw = collections.defaultdict(list)
for r in rows:
    if r["layer"] == "pred_out6" and r["pair_group"] == "all" and r["model"] == "oracle" and r["metric"].startswith(("D-IB", "R-IB")):
        raw[r["metric"]].append(float(r["raw"]))
res["oracle_raw_all_mean"] = {k: float(np.mean(v)) for k, v in raw.items()}
# ---- pairwise tests, p-values, dz, Bonferroni
with open(EXP_DIR / "results.json", encoding="utf-8") as _f:
    J = json.load(_f)["analysis"]
pw = []
for p in J["pairwise_differences"]:
    t = p["mean"] / p["se"]; pw.append(dict(a=p["a"], b=p["b"], metric=p["metric"], group=p["pair_group"], mean=p["mean"], sd=p["sd"], dz=p["mean"] / p["sd"], t0=t, p_zero=p2(t), status=p["status"], ci90=p["ci90"]))
# H_f tests too: z-test of |d|>delta (one-sided to nearest bound) p-values
hf = []
for k, v in J["H_f_tost"].items():
    m = v["mean"]; se = v["se"]
    t_ref = (abs(m) - 0.05) / se  # H0: |d|<=0.05 vs |d|>0.05
    pr = 1 - (0.5 + 0.5 * t_ref / math.sqrt(t_ref ** 2 + 2)) if t_ref > 0 else None
    hf.append(dict(rep=k, mean=m, se=se, t_vs_delta=t_ref, p_one_sided_refute=pr))
res["hf_refute_p"] = hf
tq_bonf28 = tq(1 - 0.05 / 28)
res["tcrit_df2_bonf28"] = tq_bonf28; res["tcrit_df2_bonf12"] = tq(1 - 0.05 / 12)
surv = []
for p in J["pairwise_differences"]:
    for name, tc in (("bonf28", tq_bonf28),):
        lo, hi = p["mean"] - tc * p["se"], p["mean"] + tc * p["se"]
        st = "supported" if (lo > -0.05 and hi < 0.05) else "refuted" if (lo > 0.05 or hi < -0.05) else "inconclusive"
        surv.append((p["status"], st))
res["pairwise_status_change_bonf28"] = collections.Counter("%s->%s" % x for x in surv)
hs = []
for k, v in J["H_f_tost"].items():
    tc = tq_bonf28; lo, hi = v["mean"] - tc * v["se"], v["mean"] + tc * v["se"]
    hs.append((k, "supported" if (lo > -0.05 and hi < 0.05) else "refuted" if (lo > 0.05 or hi < -0.05) else "inconclusive", [lo, hi]))
res["hf_status_bonf28"] = hs
# Delta sensitivity
sens = {}
for dl in (0.02, 0.03, 0.05, 0.08, 0.10, 0.15):
    cnt = collections.Counter()
    for p in J["pairwise_differences"]:
        lo, hi = p["ci90"]
        cnt["supported" if (lo > -dl and hi < dl) else "refuted" if (lo > dl or hi < -dl) else "inconclusive"] += 1
    h = {k: ("supported" if (v["ci90"][0] > -dl and v["ci90"][1] < dl) else "refuted" if (v["ci90"][0] > dl or v["ci90"][1] < -dl) else "inconclusive") for k, v in J["H_f_tost"].items()}
    sens[str(dl)] = dict(pairwise=dict(cnt), hf=h)
res["delta_sensitivity"] = sens
# ours - random on H-f d (pred_out6, enc)
for lay in ("pred_out6", "enc_k12"):
    dd = dcells(lay, "ours").mean(1) - dcells(lay, "random").mean(1)
    m, s = dd.mean(), dd.std(ddof=1)
    res["d_ours_minus_random_%s" % lay] = dict(per_ts=[float(x) for x in dd], mean=float(m), sd=float(s), ci90=[float(m - 2.92 * s / 3 ** .5), float(m + 2.92 * s / 3 ** .5)], p_zero=p2(m / (s / 3 ** .5)))
# ---- dependence: correlation across the 15 cells among reps/metrics, and with shared oracle denominators
def flat(k): return cells(k).ravel()
for met in ("R-IB", "D-IB"):
    names = ["%s/%s" % r for r in reps]; M = np.array([flat((r[0], r[1], met, "all")) for r in reps]); res["corr15_%s" % met] = dict(names=names, corr=np.corrcoef(M).round(3).tolist())
names = ["R-IB", "D-IB", "D-IB_area=", "D-IB_area≠"]
for r in reps:
    M = np.array([flat((r[0], r[1], m, "all")) for m in names]); res["corr15_metrics_%s/%s" % r] = np.corrcoef(M).round(3).tolist()
# within task seed centered (remove task effect) correlations
def cen(k): c = cells(k); return (c - c.mean(1, keepdims=True)).ravel()
M = np.array([cen((r[0], r[1], "R-IB", "all")) for r in reps]); res["corr_within_ts_R"] = np.corrcoef(M).round(3).tolist()
M = np.array([cen((r[0], r[1], "D-IB", "all")) for r in reps]); res["corr_within_ts_D"] = np.corrcoef(M).round(3).tolist()
# pairwise var reduction: sd of difference vs sqrt(sum var) over head-cells
for met in ("R-IB",):
    a, b = cen(("pred_out6", "ours", met, "all")), cen(("pred_out6", "random", met, "all"))
    res["R_pred_ours_vs_random_cellsd"] = dict(sd_a=float(a.std(ddof=1)), sd_b=float(b.std(ddof=1)), sd_diff=float((a - b).std(ddof=1)), indep_expect=float(math.sqrt(a.var(ddof=1) + b.var(ddof=1))))
res["pairwise"] = pw
# ---- 005 repro
def rd(p):
    with open(p, encoding="utf-8") as fh:
        return {(r["model"], r["metric"], r["pair_group"], int(r["seed"])): (float(r["raw"]), float(r["score"]) if r["score"] else float("nan")) for r in csv.DictReader(fh)}
A = rd(EXP + "/005_inductive_bias_probe/results/ib_scores.csv")
with open(E + "/results/ib_scores.csv", encoding="utf-8") as _f:
    B = {(r["model"], r["metric"], r["pair_group"], int(r["seed"])): (float(r["raw"]), float(r["score"]) if r["score"] else float("nan")) for r in csv.DictReader(_f) if r["task_seed"] == "2000" and r["layer"] == "pred_out6"}
ks = sorted(set(A) & set(B)); dr = np.array([B[k][0] - A[k][0] for k in ks]); dsr = np.array([B[k][1] - A[k][1] for k in ks])
res["repro005"] = dict(n=len(ks), raw_maxabs=float(np.abs(dr).max()), raw_exact0=int((dr == 0).sum()), score_maxabs=float(np.nanmax(np.abs(dsr))),
    baselines_bitidentical=all(A[k][0] == B[k][0] for k in ks if k[0] in ("area", "oracle", "oracle_linear", "const", "noninf")))
ma = {}
for mod in ("ours", "random"):
    for met in ("R-IB", "D-IB", "D-IB_area=", "D-IB_area≠"):
        d = np.array([B[(mod, met, "all", s)][1] - A[(mod, met, "all", s)][1] for s in HS]); ma["%s|%s" % (mod, met)] = dict(mean=float(d.mean()), rms=float(np.sqrt((d ** 2).mean())), max=float(np.abs(d).max()))
    da = np.array([A[(mod, "D-IB_area=", "all", s)][1] - A[(mod, "D-IB_area≠", "all", s)][1] for s in HS]); db = np.array([B[(mod, "D-IB_area=", "all", s)][1] - B[(mod, "D-IB_area≠", "all", s)][1] for s in HS])
    dd = db - da
    se_ind = math.sqrt(da.var(ddof=1) / 5 + db.var(ddof=1) / 5)
    res["repro005_d_%s" % mod] = dict(d005=float(da.mean()), d010=float(db.mean()), diff=float(dd.mean()), sd_paired=float(dd.std(ddof=1)), se_paired=float(dd.std(ddof=1) / 5 ** .5), t_paired=float(dd.mean() / (dd.std(ddof=1) / 5 ** .5)), sd_005=float(da.std(ddof=1)), sd_010=float(db.std(ddof=1)))
res["repro005_score_diff_by_metric"] = ma
# 010 ts2000 head-mean sd vs diffs: feature-regeneration noise relative to head-seed sd
with open(OUT + "/stats_power_effect.json", "w", encoding="utf-8") as _f:
    json.dump(res, _f, indent=1, default=str, ensure_ascii=False)
# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mus = np.linspace(-0.06, 0.06, 49)
for sd in (0.010, 0.0227, 0.030):
    ax[0].plot(mus, [power(m, sd, 3, N=8000)[0] for m in mus], label="sd=%g" % sd)
ax[0].set_xlabel("true mean difference"); ax[0].set_ylabel("P(TOST supported), n=3, delta=0.05"); ax[0].legend(); ax[0].set_title("equivalence power (MC)")
labs = ["enc/ours", "enc/random", "out6/ours", "out6/random"]
for i, r in enumerate(reps):
    d = dcells(*r).mean(1); ax[1].scatter([i] * 3, d, c="k", s=14); v = J["H_f_tost"]["%s/%s" % r]; ax[1].errorbar(i, v["mean"], yerr=[[v["mean"] - v["ci90"][0]], [v["ci90"][1] - v["mean"]]], c="C0", capsize=4)
ax[1].axhspan(-0.05, 0.05, color="g", alpha=0.15); ax[1].axhline(eff["pred_out6/area"]["mean"], c="r", ls="--", label="area baseline d"); ax[1].axhline(0, c="gray", label="oracle d (=0 by construction)")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs); ax[1].set_ylabel("d = score(area=) - score(area!=)"); ax[1].legend(fontsize=7); ax[1].set_title("H-f d: task-seed points, 90% CI, delta band")
plt.tight_layout(); plt.savefig(OUT + "/fig_power_hf.png", dpi=120)
print(json.dumps(res, indent=1, default=str, ensure_ascii=False))
