"""Compare error-only perturbation (C3 ratio A3/A0) with actual ol_feedback area ratio on the same 24 eval episodes, k=4,12."""
import numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
real=real_area()
print('level, k: C3 ratio (A_c3/A_0, 24 items) vs ol_feedback ratio (A_ol/A_real-token-read, same 24 episodes) vs ol/real-mask ; per model mean over 3 seeds')
for cond in CONDS:
  for rd in READS:
    row=[]
    for L,l in [('a026',0),('a248',8)]:
      for k in [4,12]:
        c3=[];ol=[];olm=[]
        for s in SEEDS:
          z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']; ep=z['cal__ep']-900
          q=(lv==L)&(kk==k)
          c3.append(z['cal__A_c3__'+rd][q].sum()/z['cal__A0__'+rd][q].sum())
          e=np.unique(ep[q])
          ol.append(z['area__%s__ol_feedback'%rd][e,k-1].sum()/z['area__%s__real'%rd][e,k].sum())
          olm.append(z['area__%s__ol_feedback'%rd][e,k-1].sum()/real[e,k].sum())
        row.append('%s k%d: C3 %.2f | OL/real-token %.2f | OL/mask %.2f'%(L,k,np.mean(c3),np.mean(ol),np.mean(olm)))
    print(cond[:6],rd,' || '.join(row))
