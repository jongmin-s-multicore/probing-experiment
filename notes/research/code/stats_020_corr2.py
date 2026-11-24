"""(6b) error sharing: partial correlation of readout errors given the true mask area, real tokens (reading error) and ol_feedback."""
import numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
real=real_area()[:,1:13]
def partial(a,b,c):
    out=[]
    for k in range(12):
        x,y,w=a[:,k],b[:,k],c[:,k]
        # remove level means and regress on w
        def rs(v):
            v=v.copy()
            for l in range(9): v[lidx==l]-=v[lidx==l].mean()
            return v
        x,y,w=rs(x),rs(y),rs(w)
        bx=(x*w).sum()/(w*w).sum(); by=(y*w).sum()/(w*w).sum()
        out.append(np.corrcoef(x-bx*w,y-by*w)[0,1])
    return np.array(out)
pairs=[('rd','rp_all9'),('rd','rk'),('rp_all9','rk')]
lr=np.log(np.maximum(real,1))
mask=(real>50).all(1)    # drop episodes with tiny/zero real area (log unstable) -- affects only a026/a040 late frames
print('episodes with all-12-frame real area>50px:',mask.sum())
for mode in ['real','ol_feedback','tf1']:
  for cond,s in [('single_ind',0),('multi_60_ind_160',0)]:
    z=npz(cond,s)
    L={}
    for rd in READS:
      a=z['area__%s__%s'%(rd,mode)]; a=a[:,1:13] if mode=='real' else a
      L[rd]=np.log(np.maximum(a,1.0))
    r=[]
    for a,b in pairs:
      p=partial(L[a],L[b],lr); r.append(p)
    print(mode,cond[:6],' '.join('%s-%s partial corr: k1 %.2f k6 %.2f k12 %.2f  mean %.2f |'%(a[:2],b[:2],p[0],p[5],p[11],p.mean()) for (a,b),p in zip(pairs,r)))
