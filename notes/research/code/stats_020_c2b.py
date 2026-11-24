"""C2 ratio CI by cluster bootstrap over the 24 calibration episodes; and C1 per-level ratios."""
import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R=results()
rng=np.random.RandomState(5)
print('C2 ratio all-k [95% cluster-boot CI over 24 episodes]; band [0.8,1.2]')
for rd in READS:
  for cond in CONDS:
    for s in SEEDS:
      z=npz(cond,s); lv=z['cal__level'].astype(str); ep=z['cal__ep']
      d=z['cal__A_c2__'+rd]-z['cal__A0__'+rd]; t=z['cal__dA_true']
      cells=[]
      for L in ['a248','a026']:
        q=lv==L; eps=np.unique(ep[q]); 
        dsum=np.array([d[q&(ep==e)].sum() for e in eps]); tsum=np.array([t[q&(ep==e)].sum() for e in eps])
        ix=rng.randint(0,len(eps),(4000,len(eps)))
        rb=dsum[ix].sum(1)/tsum[ix].sum(1)
        cells.append('%s %.2f [%.2f,%.2f]'%(L,dsum.sum()/tsum.sum(),*np.percentile(rb,[2.5,97.5])))
      if s==0 or rd=='rd': print(rd,cond[:6],s,' | '.join(cells))
print()
print('C1 per-level ratio readout(real tokens)/real mask area (frames 1-12). band [0.9,1.1]. rd per model; rp_all9, rk model-independent')
for rd in READS+['rp_ind']:
  for cond in CONDS:
    for s in (SEEDS if rd=='rd' else [0]):
      c=R['models'][cond][str(s)]['calibration'][rd]['c1']
      print(rd,cond[:6],s,np.round(c['ratios'],3).tolist(),'slope %.3f'%c['slope'],'pass',c['pass'])
# check model independence for rp/rk
z0=npz('single_ind',0);z1=npz('multi_60_ind_160',2)
for rd in ['rp_all9','rk','rd']:
  print(rd,'real-token area identical across models:',np.array_equal(z0['area__%s__real'%rd],z1['area__%s__real'%rd]),' A0 identical:',np.array_equal(z0['cal__A0__'+rd],z1['cal__A0__'+rd]),' A_c2 identical:',np.array_equal(z0['cal__A_c2__'+rd],z1['cal__A_c2__'+rd]),' A_c3 identical:',np.array_equal(z0['cal__A_c3__'+rd],z1['cal__A_c3__'+rd]))
