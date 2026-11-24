"""C3 deeper: item-level distribution, comparison with actual ol_feedback area inflation of a026 at k, error norm by level/k/region."""
import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
cov=cov_eval(); real=real_area()
out={}
print('== item-level C3 (a026, k=8,12): share of items individually within +-10%, median ratio A3/A0, absolute dA in px (patch-eq = /256)')
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']
    for rd in READS:
      A0,A3=z['cal__A0__'+rd],z['cal__A_c3__'+rd]
      for L in ['a026','a248']:
        for k in [4,12]:
          q=(lv==L)&(kk==k); d=A3[q]-A0[q]
          w=(np.abs(d)<=0.1*A0[q]).mean()
          out['%s/%d/%s/%s/%d'%(cond,s,rd,L,k)]=dict(within=float(w),med_ratio=float(np.median(A3[q]/A0[q])),mean_d=float(d.mean()),med_d=float(np.median(d)),sd_d=float(d.std()),pos_share=float((d>0).mean()))
for L in ['a026','a248']:
  for rd in READS:
    for k in [4,12]:
      v=[out['%s/%d/%s/%s/%d'%(c,s,rd,L,k)] for c in CONDS for s in SEEDS]
      print(L,rd,'k',k,'within10 share per model',[round(x['within'],2) for x in v],'median dA px',[round(x['med_d']) for x in v],'pos share',[round(x['pos_share'],2) for x in v])
# --- actual ol_feedback area ratio at k=12 per level vs real, vs C3 predicted inflation of a026
print()
print('== ol_feedback level-mean area / real area at k=1,12 (single_ind, mean of seeds) vs C3 a026 inflation')
for cond in CONDS:
  for rd in READS:
    r1=np.zeros(9);r12=np.zeros(9)
    for s in SEEDS:
      z=npz(cond,s); a=z['area__%s__ol_feedback'%rd]
      for l in range(9):
        r1[l]+=a[lidx==l,0].mean()/real[lidx==l,1].mean()/3; r12[l]+=a[lidx==l,11].mean()/real[lidx==l,12].mean()/3
    print(cond[:6],rd,'k1',np.round(r1,2),'k12',np.round(r12,2))
# --- error norms
print()
print('== ||zhat - z|| per patch (ol_feedback), mean over eps, by level and k; and cloth vs bg patch (real cov>=.5)')
z=npz('single_ind',0)
err=z['err__ol_feedback'].astype(np.float32)  # (900,12,196)
cl=cov[:,1:13]>=0.5
for k in [0,3,7,11]:
  row=[];rowc=[];rowb=[]
  for l in range(9):
    e=err[lidx==l,k]; c=cl[lidx==l,k]
    row.append(e.mean()); rowc.append(e[c].mean()); rowb.append(e[~c].mean())
  print('k=%d'%(k+1),'all',np.round(row,2),'\n      cloth',np.round(rowc,2),'\n      bg   ',np.round(rowb,2))
print('ind err used in C3: err_ep -> ',z['cal__err_ep'][:8], ' (index into ind episodes first 24)')
# compare the norm distribution of the 24 ind err episodes vs all ind and vs a026/a248
for k in [3,11]:
  ind=err[lidx==4,k]; print('k=%d'%(k+1),'ind first24 mean norm %.3f; all ind %.3f; a026 %.3f; a248 %.3f'%(ind[:24].mean(),ind.mean(),err[lidx==0,k].mean(),err[lidx==8,k].mean()))
json.dump(out,open(OUT+'/c3_item_summary.json','w'))
