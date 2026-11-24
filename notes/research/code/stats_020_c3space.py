"""(2) spatial placement of the C3 error: where the ind error (norm^2) lands relative to the target episode's cloth patches. Norm only (error vectors are not stored)."""
import numpy as np, sys, json
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
cov=cov_eval()
res={}
for cond in CONDS:
  s=0; z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']; ee=z['cal__err_ep']; ep=z['cal__ep']-900
  err=z['err__ol_feedback'].astype(np.float64)
  for L in ['a026','a248']:
    for k in [1,4,8,12]:
      q=np.where((lv==L)&(kk==k))[0]
      fr_bg_target=[];fr_cloth_target=[];fr_cloth_src=[];n_ind_cloth_on_bg=[];tot=[];ratio_cb=[]
      for i in q:
        e=err[400+ee[i],k-1]**2; tgt=cov[ep[i],k]>=0.5; src=cov[400+ee[i],k]>=0.5
        t=e.sum(); tot.append(np.sqrt(e.mean()))
        fr_bg_target.append(e[~tgt].sum()/t); fr_cloth_target.append(e[tgt].sum()/t); fr_cloth_src.append(e[src].sum()/t)
        n_ind_cloth_on_bg.append((src&~tgt).sum())
        # norm per patch: target cloth vs bg
        ratio_cb.append((np.sqrt(e[tgt]).mean() if tgt.any() else np.nan)/np.sqrt(e[~tgt]).mean())
      res['%s/%s/k%d'%(cond,L,k)]=dict(rms_norm=np.mean(tot),share_on_target_bg=np.mean(fr_bg_target),share_on_target_cloth=np.mean(fr_cloth_target),share_on_src_cloth=np.mean(fr_cloth_src),src_cloth_patches_on_target_bg=np.mean(n_ind_cloth_on_bg),target_cloth_patches=np.mean([(cov[ep[i],k]>=0.5).sum() for i in q]),norm_ratio_cloth_over_bg=np.nanmean(ratio_cb))
for k,v in res.items(): print(k,{a:round(float(b),3) for a,b in v.items()})
json.dump(res,open(OUT+'/c3_error_space.json','w'),default=float)
# the same for the REAL ol_feedback rollout error of the target level itself (a026 own error at frame k): where is its norm relative to own cloth
print('\nown ol_feedback error of the same level (single_ind s0): share of squared norm on own cloth patches vs fraction of patches that are cloth')
z=npz('single_ind',0); err=z['err__ol_feedback'].astype(np.float64)
for l,L in [(0,'a026'),(4,'ind'),(8,'a248')]:
  for k in [1,4,12]:
    sh=[];fp=[]
    for e in np.where(lidx==l)[0]:
      c=cov[e,k]>=0.5; q=err[e,k-1]**2
      if c.any(): sh.append(q[c].sum()/q.sum()); fp.append(c.mean())
    print(L,'k',k,'share of err^2 on own cloth %.2f vs patch fraction %.3f'%(np.mean(sh),np.mean(fp)))
