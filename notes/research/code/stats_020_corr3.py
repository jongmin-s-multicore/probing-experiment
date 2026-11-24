"""(6c) item-level correlation of C3 area change across readouts; (3) k-dependence of C3 error vs err norm"""
import numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']
    d={rd:(z['cal__A_c3__'+rd]-z['cal__A0__'+rd]) for rd in READS}
    out=[]
    for L in ['a026','a248']:
      q=(lv==L)&(kk>=4)
      out.append('%s: rd-rk %.2f rd-rp %.2f rp-rk %.2f'%(L,np.corrcoef(d['rd'][q],d['rk'][q])[0,1],np.corrcoef(d['rd'][q],d['rp_all9'][q])[0,1],np.corrcoef(d['rp_all9'][q],d['rk'][q])[0,1]))
    print(cond[:6],s,' | '.join(out))
# relation between C3 area change of a026 items and the err-episode's mean error norm at k (use ind eval eps first 24: rows 400..423 of the eval arrays)
print()
for cond in CONDS:
  s=0; z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']; ee=z['cal__err_ep']
  err=z['err__ol_feedback'].astype(np.float32)   # (900,12,196); ind eval eps are 400..499
  for rd in READS:
    cs=[]
    for k in [4,8,12]:
      q=(lv=='a026')&(kk==k)
      norm=np.array([err[400+e,k-1].mean() for e in ee[q]]); d=(z['cal__A_c3__'+rd]-z['cal__A0__'+rd])[q]
      cs.append('k%d corr(item dA, mean ||err|| of its ind error episode)=%.2f'%(k,np.corrcoef(norm,d)[0,1]))
    print(cond[:6],s,rd,' ; '.join(cs))
