"""(6) readout dependence: episode-level correlation of area, within-level residual correlation, patch-level score correlation, between-model drop correlation."""
import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
real=real_area(); cov=cov_eval()
def resid_within_level(x):      # x (900,12) -> subtract level x k mean
    y=x.copy()
    for l in range(9): y[lidx==l]-=y[lidx==l].mean(0)
    return y
def corr(a,b): a=a.ravel();b=b.ravel(); ok=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[ok],b[ok])[0,1]
pairs=[('rd','rp_all9'),('rd','rk'),('rp_all9','rk')]
print('Episode-level corr between readouts of log(A) for ol_feedback (pooled over k): raw | within level x k residual (shared episode-specific error) ; k=12 only residual')
res={}
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s)
    L={rd:np.log(np.maximum(z['area__%s__ol_feedback'%rd],1.0)) for rd in READS}
    Lr={rd:np.log(np.maximum(z['area__%s__real'%rd][:,1:13],1.0)) for rd in READS}
    row=[]
    for a,b in pairs:
      row.append((corr(L[a],L[b]),corr(resid_within_level(L[a]),resid_within_level(L[b])),corr(resid_within_level(L[a])[:,11],resid_within_level(L[b])[:,11]),corr(resid_within_level(Lr[a]),resid_within_level(Lr[b]))))
    res['%s/%d'%(cond,s)]=row
    print(cond[:6],s,' '.join('%s-%s raw %.2f resid %.2f resid_k12 %.2f realtok_resid %.2f |'%(a[:2],b[:2],*r) for (a,b),r in zip(pairs,row)))
# patch-level correlation of predicted scores (rp_all9 s vs rk cov-estimate) on ol_feedback, and of excess
print('\npatch-level corr (RP score vs RK cov-estimate), pooled eps x k x patches: real tokens, ol_feedback; and of the excess vs real (pred-real)')
for cond in CONDS:
  for s in SEEDS[:1]:
    z=npz(cond,s)
    for m in ['real','ol_feedback']:
      a=z['score__rp_all9__%s'%m].astype(np.float32); b=z['score__rk__%s'%m].astype(np.float32)
      if m=='real': a,b=a[:,1:],b[:,1:]
      sub=slice(0,None,3)
      print(cond[:6],s,m,'pearson %.3f'%corr(a[sub],b[sub]))
    ar=z['score__rp_all9__real'][:,1:].astype(np.float32); br=z['score__rk__real'][:,1:].astype(np.float32)
    ea=z['score__rp_all9__ol_feedback'].astype(np.float32)-ar; eb=z['score__rk__ol_feedback'].astype(np.float32)-br
    print('   excess corr (pred-real) RP vs RK pearson %.3f'%corr(ea[::3],eb[::3]))
    # patch-level classification agreement vs true cover
    th=prep_meta()['rp']['all9']
    c=cov[:,1:13]>=0.5
    fa=(a>=0.045); fb=(b>=0.5)
    print('   ol_feedback foreground-call agreement RP vs RK (patches): %.3f ; each vs real mask-patch (accuracy) RP %.3f RK %.3f'%((fa==fb).mean(),(fa==c).mean(),(fb==c).mean()))
# between-model: corr of S12 and drop over 6 models and 3 readouts
o=json.load(open(OUT+'/recompute_S.json'))
print('\nacross the 6 models: values of (S12) by readout; Pearson between readouts; rank')
M=[(c,s) for c in CONDS for s in SEEDS]
for key in ['S12','drop']:
  V={rd:np.array([ (o['%s/%d/%s/ol_feedback'%(c,s,rd)]['S'][11] if key=='S12' else o['%s/%d/%s/ol_feedback'%(c,s,rd)]['drop']) for c,s in M]) for rd in READS}
  print(key,{rd:np.round(v,2).tolist() for rd,v in V.items()})
  print('  pearson',{'%s-%s'%(a[:2],b[:2]):round(float(np.corrcoef(V[a],V[b])[0,1]),3) for a,b in pairs})
  # within-condition (seed variation only), demeaned per condition
  W={rd:np.concatenate([V[rd][i*3:(i+1)*3]-V[rd][i*3:(i+1)*3].mean() for i in range(2)]) for rd in READS}
  print('  within-condition (seed) pearson',{'%s-%s'%(a[:2],b[:2]):round(float(np.corrcoef(W[a],W[b])[0,1]),3) for a,b in pairs})
