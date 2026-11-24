"""(4) S_12 seed sd, 18-level threshold feasibility. Output prints."""
import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
o=json.load(open(OUT+'/recompute_S.json'))
R=results()
print('S_12 per seed, mean, sd(ddof1), within-seed bootstrap SD (episode bootstrap), per cond/readout/mode ol_feedback')
res={}
for cond in CONDS:
  for rd in ['rd','rp_all9','rp_ind','rk']:
    v=np.array([o['%s/%d/%s/ol_feedback'%(cond,s,rd)]['S'][11] for s in SEEDS])
    w=np.array([o['%s/%d/%s/ol_feedback'%(cond,s,rd)]['S_boot_sd'][11] for s in SEEDS])
    # pooled sd across 3 seeds incl. per-seed within-sampling
    res[(cond,rd)]=(v,w)
    print(cond[:6],rd,'S12',np.round(v,3),'mean %.3f sd %.3f range %.3f | within-seed boot SD %s'%(v.mean(),v.std(ddof=1),v.max()-v.min(),np.round(w,3)))
print()
print('sd of 2-df chi-square CI: sd_true in [0.52, 6.28] x sd_hat (95%)')
from math import sqrt
# chi2 quantiles for df=2: p=0.025 -> 0.0506; p=0.975 -> 7.378
lo,hi=sqrt(2/7.378),sqrt(2/0.05064)
print(lo,hi)
for cond in CONDS:
  for rd in ['rd','rp_all9','rk']:
    v,w=res[(cond,rd)]; sd=v.std(ddof=1)
    print(cond[:6],rd,'sd_hat %.3f  95%% CI of true between-seed sd [%.3f, %.3f]'%(sd,sd*lo,sd*hi))
# 018 arms: difference of two arm means with n seeds each: SE = sd*sqrt(2/n)
print()
print('Illustrative MDD (two-sided alpha .05, power .8, t-approx with df=2(n-1)) for O-N using sd_hat of (b) S12 (pooled over readouts): ')
sds=[res[(CONDS[1],rd)][0].std(ddof=1) for rd in ['rd','rp_all9','rk']]
print('sd_hat per readout',np.round(sds,3),'rms %.3f'%np.sqrt(np.mean(np.square(sds))))
sd=np.sqrt(np.mean(np.square(sds)))
# t critical values
tcrit={4:2.776,8:2.306}; tpow={4:0.941,8:0.889}   # t_{.975,df}, t_{.80,df}
for n,df in [(3,4),(5,8)]:
    se=sd*sqrt(2/n); print('n=%d/arm df=%d: SE %.3f, MDD ~ %.3f'%(n,df,se,(tcrit[df]+tpow[df])*se))
# readout-to-readout spread vs seed sd
print()
for cond in CONDS:
  m=[res[(cond,rd)][0].mean() for rd in ['rd','rp_all9','rk']]
  print(cond[:6],'mean S12 by readout',np.round(m,3),'spread (max-min) %.3f'%(max(m)-min(m)))
# drop sd
print()
for cond in CONDS:
  for rd in ['rd','rp_all9','rk']:
    d=np.array([o['%s/%d/%s/ol_feedback'%(cond,s,rd)]['drop'] for s in SEEDS]); print(cond[:6],rd,'drop',np.round(d,3),'mean %.3f sd %.3f'%(d.mean(),d.std(ddof=1)))
# 18-levels: model-level S12 across 6 models single vs multi
print()
for rd in ['rd','rp_all9','rk']:
    a=res[(CONDS[0],rd)][0]; b=res[(CONDS[1],rd)][0]
    se=np.sqrt(a.var(ddof=1)/3+b.var(ddof=1)/3)
    print(rd,'S12 multi - single = %.3f (Welch SE %.3f; 3 vs 3 seeds)'%(b.mean()-a.mean(),se))
