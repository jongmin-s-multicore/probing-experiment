"""021 stats: tol sensitivity, CI-based variant, item concentration, LOO, data checks, cross-model identity."""
import sys; sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
import json
A=load_all(); rows=json.load(open(OUT/'stats_cells.json'))
L={(r['cond'],r['seed'],r['ro'],r['lv'],r['k'],r['arm']):r for r in rows}
np.set_printoptions(precision=4,suppress=True)
# data checks
print('== data checks')
for key,a in A.items():
    bad=[k for k,v in a.items() if v.dtype.kind=='f' and not np.isfinite(v).all()]
    print(key,'nonfinite arrays:',bad)
ref=A[('single_ind',0)]
for key,a in A.items():
    same=lambda n: bool(np.array_equal(a[n],ref[n]))
    print(key,'same cal__ep/err_ep/err_row/mask_B/mask_C/own_row as ref:',same('cal__ep'),same('cal__err_ep'),same('cal__err_row'),same('mask_B'),same('mask_C'),same('cal__own_row'),
          '| base rk identical:',same('area__rk__base'),' rp_all9:',same('area__rp_all9__base'),' rd:',same('area__rd__base'),' err_norm same:',same('err_norm'))
a=ref
print('item structure: unique eps per (lv,k):',{(lv,k):len(set(a['cal__ep'][cellmask(a,lv,k)])) for lv in['a026','a248'] for k in[1,4,8,12]})
print('same episodes across k (a026):',all(set(a['cal__ep'][cellmask(a,'a026',1)])==set(a['cal__ep'][cellmask(a,'a026',k)]) for k in [4,8,12]))
print('distinct donors (err_ep) per a026,k:',{k:len(set(a['cal__err_ep'][cellmask(a,'a026',k)])) for k in [1,4,8,12]})
# tol sensitivity of the 12 cells
vc=[(ro,k,s) for ro in['rd','rk'] for k in[8,12] for s in SEEDS]
Bv=np.array([abs(L[('single_ind',s,ro,'a026',k,'B_only')]['rel']) for ro,k,s in vc]); Cv=np.array([L[('single_ind',s,ro,'a026',k,'C_only')]['rel'] for ro,k,s in vc])
print('== B_only |rel| max',Bv.max(),'min',Bv.min(),' C_only rel sorted',np.sort(Cv))
def lab(t):
    nB=(Bv>t).sum(); nC=(np.abs(Cv)>t).sum()
    return 'readout_side' if nB==12 else ('test_side' if nB==0 and nC==12 else 'unresolved'),nB,nC
for t in [0.001,0.002,0.005,0.01,0.02,0.03,0.0367,0.04,0.05,0.075,0.1,0.15,0.1727,0.18,0.2,0.3]:
    print('tol',t,lab(t))
# CI-based: C shaken if CI excludes [-0.1,0.1]?  (CI lower>0.1) ; B 'not shaken' if CI within [-0.1,0.1]
cl=[L[('single_ind',s,ro,'a026',k,'C_only')] for ro,k,s in vc]; bl=[L[('single_ind',s,ro,'a026',k,'B_only')] for ro,k,s in vc]
print('C cells with CI lo>0.1:',sum(c['lo']>0.1 for c in cl),' CI lo>0:',sum(c['lo']>0 for c in cl),' CI includes 0:',sum(c['lo']<=0<=c['hi'] for c in cl))
print('B cells with CI inside (-0.1,0.1):',sum((b['lo']>-0.1 and b['hi']<0.1) for b in bl),' max|CI end|',max(max(abs(b['lo']),abs(b['hi'])) for b in bl))
# item concentration, LOO, a026 C_only
print('== per-item concentration (C_only delta, a026, single_ind)')
conc={}
for ro in ['rd','rk']:
  for k in [8,12]:
    for s in SEEDS:
        a=A[('single_ind',s)]; m=cellmask(a,'a026',k)
        d=a[f'area__{ro}__C_only'][m]-a[f'area__{ro}__base'][m]; b=a[f'area__{ro}__base'][m]
        tot=d.sum(); pos=np.sort(d)[::-1]
        loo=np.array([(d.sum()-d[i])/(b.sum()-b[i]) for i in range(24)])
        top1=pos[0]/tot if tot>0 else np.nan; top3=pos[:3].sum()/tot if tot>0 else np.nan
        n_pos=(d>0).sum(); n_gt=(d>0.1*b).sum()
        conc[f'{ro}/k{k}/s{s}']=dict(rel=tot/b.sum(),top1=top1,top3=top3,n_pos=int(n_pos),n_item_gt10pct=int(n_gt),loo_min=float(loo.min()),loo_max=float(loo.max()),median_item_rel=float(np.median(d/b)),mean_item_rel=float(np.mean(d/b)))
        print(ro,k,s,'rel %.3f top1 %.2f top3 %.2f n_pos %d n>10%% %d LOO[%.3f,%.3f] median item rel %.3f'%(tot/b.sum(),top1,top3,n_pos,n_gt,loo.min(),loo.max(),np.median(d/b)))
json.dump(conc,open(OUT/'stats_concentration.json','w'),indent=1)
# base area distribution a026
a=ref
for k in [8,12]:
    m=cellmask(a,'a026',k); print('a026 k',k,'base rk area per item: mean %.0f min %.0f max %.0f; rd base mean %.0f'%(a['area__rk__base'][m].mean(),a['area__rk__base'][m].min(),a['area__rk__base'][m].max(),a['area__rd__base'][m].mean()))
# corr of item deltas RD vs RK, and across seeds
print('== item-level delta correlation (C_only a026 k12)')
for s in SEEDS:
    a=A[('single_ind',s)]; m=cellmask(a,'a026',12)
    drd=a['area__rd__C_only'][m]-a['area__rd__base'][m]; drk=a['area__rk__C_only'][m]-a['area__rk__base'][m]
    print('s',s,'corr RD,RK deltas',np.corrcoef(drd,drk)[0,1])
ds=[]
for s in SEEDS:
    a=A[('single_ind',s)]; m=cellmask(a,'a026',12); ds.append(a['area__rk__C_only'][m]-a['area__rk__base'][m])
print('corr across seeds (RK k12 item deltas):',np.corrcoef(ds)[0,1],np.corrcoef(ds)[0,2],np.corrcoef(ds)[1,2])
# k8 vs k12 same-seed corr
for s in SEEDS:
    a=A[('single_ind',s)]; m8=cellmask(a,'a026',8); m12=cellmask(a,'a026',12)
    # items ordered by ep?
    o8=np.argsort(a['cal__ep'][m8]); o12=np.argsort(a['cal__ep'][m12])
    d8=(a['area__rk__C_only'][m8]-a['area__rk__base'][m8])[o8]; d12=(a['area__rk__C_only'][m12]-a['area__rk__base'][m12])[o12]
    print('s',s,'corr k8,k12 RK deltas',np.corrcoef(d8,d12)[0,1])
# between-seed spread
print('== seed spread of C_only rel (single_ind a026): mean, sd, CV')
for ro in ['rd','rk']:
    for k in [8,12]:
        v=np.array([L[('single_ind',s,ro,'a026',k,'C_only')]['rel'] for s in SEEDS]); print(ro,k,v,'mean %.3f sd %.3f'%(v.mean(),v.std(ddof=1)))
