"""(8) drop relative to baselines (tf1, persistence, real_tokens, noise) with paired cluster bootstrap (exact RandomState(20) indices)."""
import numpy as np, sys, json
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
import importlib.util
from stats_020_common import *
real=real_area(); real12=real[:,1:13]
rng=np.random.RandomState(20); idx=[np.where(lidx==l)[0][rng.randint(0,100,size=(2000,100))] for l in range(9)]
def boot(pred):
    pm=np.stack([pred[i].mean(1) for i in idx],1); rm=np.stack([real12[i].mean(1) for i in idx],1)
    lp,lr=np.log(pm),np.log(rm); mx,my=lr.mean(1,keepdims=True),lp.mean(1,keepdims=True)
    return ((lr-mx)*(lp-my)).sum(1)/((lr-mx)**2).sum(1)      # (B,12)
def point(pred):
    pm=np.stack([pred[lidx==l].mean(0) for l in range(9)]); rm=np.stack([real12[lidx==l].mean(0) for l in range(9)])
    return np.array([np.polyfit(np.log(rm[:,k]),np.log(pm[:,k]),1)[0] for k in range(12)])
def dr(S): return S[...,0]-S[...,11]
print('drop (S1-S12) minus baseline drop, point [95% paired-boot CI]; ol_feedback minus {persistence, tf1, real_tokens, noise}')
res={}
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s)
    for rd in READS:
      ol=z['area__%s__ol_feedback'%rd]; pers=np.repeat(z['area__%s__real'%rd][:,:1],12,1); tf=z['area__%s__tf1'%rd]; rt=z['area__%s__real'%rd][:,1:13]
      bo=boot(ol); line=[]
      for name,b in [('persist',pers),('tf1',tf),('realtok',rt)]+([('noise',z['area__%s__noise'%rd])] if rd!='rd' else []):
        bb=boot(b); d=dr(bo)-dr(bb); pt=dr(point(ol))-dr(point(b))
        res['%s/%d/%s/%s'%(cond,s,rd,name)]=[float(pt),*np.percentile(d,[2.5,97.5])]
        line.append('%s %.3f[%.3f,%.3f]'%(name,pt,*np.percentile(d,[2.5,97.5])))
      print(cond[:6],s,rd,' | '.join(line))
json.dump(res,open(OUT+'/baseline_drops.json','w'))
print('\nSeeds where (ol drop - persistence drop) < 0.2 :')
for k,v in res.items():
    if k.endswith('persist') and v[0]<0.2: print(' ',k,round(v[0],3))
