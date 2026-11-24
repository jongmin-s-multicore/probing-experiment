"""(1) Independent recomputation of S_k, drop, bootstrap CI (exact replicate of RandomState(20) + a fresh seed), C1/C2/C3, validity, vs results.json.
Output: analysis/recompute_S.json, recompute_diff.txt"""
import json, numpy as np, sys
sys.path.insert(0, '/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R = results()
real = real_area()                      # (900,13)
real12 = real[:, 1:13]

def lm(a):                              # level means (9,K)
    return np.stack([a[lidx == l].mean(0) for l in range(9)])

def slope(pred_lm, real_lm):            # (9,) each; independent: polyfit on logs, drop levels <=0
    ok = (pred_lm > 0) & (real_lm > 0) & np.isfinite(pred_lm)
    if ok.sum() < 3: return np.nan
    return np.polyfit(np.log(real_lm[ok]), np.log(pred_lm[ok]), 1)[0]

def S_curve(pred):                      # pred (900,12)
    p, r = lm(pred), lm(real12)
    return np.array([slope(p[:, k], r[:, k]) for k in range(12)])

def make_boot(seed, B=2000):
    rng = np.random.RandomState(seed)
    out = []
    for l in range(9):
        mem = np.where(lidx == l)[0]
        out.append(mem[rng.randint(0, 100, size=(B, 100))])
    return out

def boot_S(pred, idx):                  # -> (B,12)
    B = idx[0].shape[0]
    pm = np.stack([pred[i].mean(1) for i in idx], 1)       # (B,9,12)
    rm = np.stack([real12[i].mean(1) for i in idx], 1)
    lp, lr = np.log(np.where(pm > 0, pm, np.nan)), np.log(rm)
    # vectorised OLS over levels
    mx, my = lr.mean(1, keepdims=True), lp.mean(1, keepdims=True)
    return ((lr - mx) * (lp - my)).sum(1) / ((lr - mx) ** 2).sum(1)

idx_exact = make_boot(20)
idx_new = make_boot(777)
MODES = ['ol_feedback', 'ol_reset', 'tf1', 'noise', 'persistence', 'real_tokens']
rows = []; maxdiff = dict(S=0, drop=0, ci=0, c1=0, c2=0, c3=0)
out = {}
for cond in CONDS:
    for s in SEEDS:
        z = npz(cond, s)
        m = R['models'][cond][str(s)]
        for rd in ['rd', 'rp_all9', 'rp_ind', 'rk']:
            for mode in MODES:
                if mode == 'persistence': pred = np.repeat(z['area__%s__real' % rd][:, :1], 12, 1)
                elif mode == 'real_tokens': pred = z['area__%s__real' % rd][:, 1:13]
                else:
                    key = 'area__%s__%s' % (rd, mode)
                    pred = z[key]
                    if not np.isfinite(pred).all(): continue
                S = S_curve(pred)
                ref = m['readouts'][rd][mode]
                d = np.nanmax(np.abs(S - np.array(ref['S'], float)))
                maxdiff['S'] = max(maxdiff['S'], d)
                bs = boot_S(pred, idx_exact)
                drop = S[0] - S[11]
                dd = abs(drop - ref['drop_S1_minus_S12']); maxdiff['drop'] = max(maxdiff['drop'], dd)
                db = bs[:, 0] - bs[:, 11]
                lo, hi = np.percentile(db, [2.5, 97.5])
                maxdiff['ci'] = max(maxdiff['ci'], abs(lo - ref['drop_ci95']['lo']), abs(hi - ref['drop_ci95']['hi']))
                bn = boot_S(pred, idx_new); dn = bn[:, 0] - bn[:, 11]
                out['%s/%d/%s/%s' % (cond, s, rd, mode)] = dict(S=S.tolist(), drop=float(drop), ci_exact=[float(lo), float(hi)],
                    ci_newseed=[float(np.percentile(dn, 2.5)), float(np.percentile(dn, 97.5))],
                    S_ci=[[float(np.percentile(bs[:, k], 2.5)), float(np.percentile(bs[:, k], 97.5))] for k in range(12)],
                    S_boot_sd=bs.std(0).tolist())
        # C1 / C2 / C3
        for rd in READS + ['rp_ind']:
            rl = lm(z['area__%s__real' % rd][:, 1:13]).mean(1); gl = lm(real12).mean(1)
            ratios = rl / gl
            sl = slope(rl, gl)
            ref = m['calibration'][rd]['c1']
            maxdiff['c1'] = max(maxdiff['c1'], np.abs(ratios - np.array(ref['ratios'])).max(), abs(sl - ref['slope']))
            lv, kk = z['cal__level'].astype(str), z['cal__k']
            A0, A2, A3, dT = z['cal__A0__' + rd], z['cal__A_c2__' + rd], z['cal__A_c3__' + rd], z['cal__dA_true']
            for L in ['a248', 'a026']:
                mk = lv == L
                r2 = (A2[mk] - A0[mk]).sum() / dT[mk].sum()
                maxdiff['c2'] = max(maxdiff['c2'], abs(r2 - m['calibration'][rd]['c2'][L]['ratio']))
                for k in [1, 4, 8, 12]:
                    q = mk & (kk == k)
                    rel = A3[q].sum() / A0[q].sum() - 1
                    maxdiff['c3'] = max(maxdiff['c3'], abs(rel - m['calibration'][rd]['c3']['%s/k%d' % (L, k)]['rel_change']))
json.dump(out, open(OUT + '/recompute_S.json', 'w'))
print('max abs diffs vs results.json:', maxdiff)
# MC error of CI endpoints (exact vs new seed)
dif = [max(abs(v['ci_exact'][0] - v['ci_newseed'][0]), abs(v['ci_exact'][1] - v['ci_newseed'][1])) for k, v in out.items()]
print('max |CI endpoint diff| exact-seed vs new seed (drop CI):', max(dif))
