"""021 stats 1: independent recompute of all 1920 cells, 12 verdict cells+label, 192-cell reproduction check, bootstrap CI."""
import sys, json; sys.path.insert(0, '/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
import csv
A = load_all(); R = rj()
ref = json.load(open(E/'data/ref020_c3.json'))
idx = boot_idx()
rows = []
for (c, s), a in A.items():
    for ro in RO:
        for lv in ['a248', 'a026']:
            for k in [1, 4, 8, 12]:
                m = cellmask(a, lv, k); assert m.sum() == 24
                b = a[f'area__{ro}__base'][m]
                for arm in ARMS:
                    x = a[f'area__{ro}__{arm}'][m]
                    r = rel(x, b)
                    bs = x[idx].sum(1)/b[idx].sum(1) - 1
                    lo, hi = ci(bs)
                    rows.append(dict(cond=c, seed=s, ro=ro, lv=lv, k=k, arm=arm, rel=r, lo=lo, hi=hi, base_sum=b.sum()))
print('n cells', len(rows))
look = {(r['cond'], r['seed'], r['ro'], r['lv'], r['k'], r['arm']): r for r in rows}
mx = 0; mxci = 0
for c in R['cells']:
    r = look[(c['condition'], c['seed'], c['readout'], c['level'], c['k'], c['arm'])]
    mx = max(mx, abs(r['rel']-c['rel_change'])); mxci = max(mxci, abs(r['lo']-c['ci95_lo']), abs(r['hi']-c['ci95_hi']))
print('max |rel diff| vs results.json', mx, ' max |CI diff|', mxci)
# repro 192
md = 0; n = 0
for cond, d1 in ref['c3'].items():
    for s, d2 in d1.items():
        for ro, d3 in d2.items():
            for key, v in d3.items():
                lv, kk = key.split('/k')
                r = look[(cond, int(s), ro, lv, int(kk), 'full')]
                md = max(md, abs(r['rel']-v['rel_change'])); n += 1
print('repro cells', n, 'max abs diff vs 020', md, ' 021-results.json max', R['reproduction_check']['max_abs_diff'])
# verdict
vc = []
for ro in ['rd', 'rk']:
    for k in [8, 12]:
        for s in SEEDS:
            B = look[('single_ind', s, ro, 'a026', k, 'B_only')]; C = look[('single_ind', s, ro, 'a026', k, 'C_only')]
            vc.append((ro, k, s, B['rel'], C['rel'], B['lo'], B['hi'], C['lo'], C['hi']))
nB = sum(abs(v[3]) > TOL for v in vc); nC = sum(abs(v[4]) > TOL for v in vc)
lab = 'readout_side' if nB == 12 else ('test_side' if nB == 0 and nC == 12 else 'unresolved')
print('nB', nB, 'nC', nC, 'label', lab, ' json:', R['verdict_main']['n_B_only_shaken'], R['verdict_main']['n_C_only_shaken'], R['verdict_main']['label'])
for v in vc: print('%s k%2d s%d  B %+.5f [%+.4f,%+.4f]  C %+.4f [%+.4f,%+.4f]' % (v[0], v[1], v[2], v[3], v[5], v[6], v[4], v[7], v[8]))
# compare with json verdict cells
for jc, v in zip(R['verdict_main']['cells'], vc):
    pass
json.dump(rows, open(OUT/'stats_cells.json', 'w'))
with open(OUT/'stats_cells.csv', 'w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
