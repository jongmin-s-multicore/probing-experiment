"""(5) leave-one-level-out, regression-variant sensitivity of S_k / drop. Output analysis/loo.json + prints"""
import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
real=real_area(); real12=real[:,1:13]
def lm(a): return np.stack([a[lidx==l].mean(0) for l in range(9)])
rl=lm(real12)
def sl(p,r,keep):
    keep=np.array(keep); return np.polyfit(np.log(r[keep]),np.log(p[keep]),1)[0]
out={}
print('real level-mean area at k=1 and 12:',np.round(rl[:,0]).tolist(),np.round(rl[:,11]).tolist())
x=np.log(rl[:,11]); h=1/9+(x-x.mean())**2/((x-x.mean())**2).sum(); print('leverage at k=12 by level',dict(zip(LEVELS,np.round(h,2))))
x=np.log(rl[:,0]); h=1/9+(x-x.mean())**2/((x-x.mean())**2).sum(); print('leverage at k=1 by level',dict(zip(LEVELS,np.round(h,2))))
for cond in CONDS:
  for rd in ['rd','rp_all9','rk']:
    tab=[]
    for s in SEEDS:
      z=npz(cond,s); p=lm(z['area__%s__ol_feedback'%rd]); 
      full=[sl(p[:,k],rl[:,k],range(9)) for k in (0,11)]
      loo={}
      for l in range(9):
        keep=[i for i in range(9) if i!=l]
        s1,s12=[sl(p[:,k],rl[:,k],keep) for k in (0,11)]
        loo[LEVELS[l]]=(s1,s12,s1-s12)
      # drop pairs of ends
      var={}
      var['no_a026']=[sl(p[:,k],rl[:,k],range(1,9)) for k in (0,11)]
      var['no_a026_a040']=[sl(p[:,k],rl[:,k],range(2,9)) for k in (0,11)]
      var['no_a026_a248']=[sl(p[:,k],rl[:,k],range(1,8)) for k in (0,11)]
      var['only_a060_a160_ind(train)']=[sl(p[:,k],rl[:,k],[2,4,6]) for k in (0,11)]
      var['only_ood_small(a026,a040)']=[sl(p[:,k],rl[:,k],[0,1,2]) for k in (0,11)]
      var['only_ood_large(a125..a248)']=[sl(p[:,k],rl[:,k],[4,5,6,7,8]) for k in (0,11)]
      # pooled episode-level regression (all episodes, log area) rather than level means; exclude zero
      pe=z['area__%s__ol_feedback'%rd]; 
      def epi(k):
          ok=(pe[:,k]>0)&(real12[:,k]>0); return np.polyfit(np.log(real12[ok,k]),np.log(pe[ok,k]),1)[0],(~ok).sum()
      (e1,n1),(e12,n12)=epi(0),epi(11)
      # median level aggregates
      pm=np.stack([np.median(pe[lidx==l],0) for l in range(9)]); rm=np.stack([np.median(real12[lidx==l],0) for l in range(9)])
      med=[sl(pm[:,k],rm[:,k],range(9)) for k in (0,11)]
      # geometric mean aggregate
      pg=np.stack([np.exp(np.mean(np.log(np.maximum(pe[lidx==l],1)),0)) for l in range(9)])
      rg=np.stack([np.exp(np.mean(np.log(np.maximum(real12[lidx==l],1)),0)) for l in range(9)])
      geo=[sl(pg[:,k],rg[:,k],range(9)) for k in (0,11)]
      # curvature: quadratic fit coefficient at k=12
      q=np.polyfit(np.log(rl[:,11]),np.log(p[:,11]),2)[0]
      out['%s/%d/%s'%(cond,s,rd)]=dict(full=full,loo=loo,var=var,episode_level=[e1,e12,int(n1),int(n12)],median=med,geo=geo,quad_coef=float(q),
                                       min_ep_area=[float(pe[:,0].min()),float(pe[:,11].min())],n_zero=int((pe<=0).sum()))
for cond in CONDS:
  print('\n==',cond)
  for rd in ['rd','rp_all9','rk']:
    print(rd,'(mean over seeds) full S1,S12,drop:',np.round(np.mean([out['%s/%d/%s'%(cond,s,rd)]['full'] for s in SEEDS],0),3).tolist(), 'drop',round(np.mean([out['%s/%d/%s'%(cond,s,rd)]['full'][0]-out['%s/%d/%s'%(cond,s,rd)]['full'][1] for s in SEEDS]),3))
    print('  LOO drop by omitted level [min over seeds .. max]:',{l:(round(min(out['%s/%d/%s'%(cond,s,rd)]['loo'][l][2] for s in SEEDS),3),round(max(out['%s/%d/%s'%(cond,s,rd)]['loo'][l][2] for s in SEEDS),3)) for l in LEVELS})
    print('  LOO S12 omitted level (seed-mean):',{l:round(np.mean([out['%s/%d/%s'%(cond,s,rd)]['loo'][l][1] for s in SEEDS]),3) for l in LEVELS})
    for v in out['%s/0/%s'%(cond,rd)]['var']:
      a=np.array([out['%s/%d/%s'%(cond,s,rd)]['var'][v] for s in SEEDS]); print('  %-30s S1 %.3f S12 %.3f drop %.3f (min drop over seeds %.3f)'%(v,a[:,0].mean(),a[:,1].mean(),(a[:,0]-a[:,1]).mean(),(a[:,0]-a[:,1]).min()))
    a=np.array([out['%s/%d/%s'%(cond,s,rd)]['episode_level'] for s in SEEDS]); print('  episode-level pooled regression S1 %.3f S12 %.3f drop %.3f (zero-area episodes at k1/k12: %s)'%(a[:,0].mean(),a[:,1].mean(),(a[:,0]-a[:,1]).mean(),a[:,2:].sum(0).tolist()))
    a=np.array([out['%s/%d/%s'%(cond,s,rd)]['median'] for s in SEEDS]); print('  median-aggregate: S1 %.3f S12 %.3f drop %.3f'%(a[:,0].mean(),a[:,1].mean(),(a[:,0]-a[:,1]).mean()))
    a=np.array([out['%s/%d/%s'%(cond,s,rd)]['geo'] for s in SEEDS]); print('  geomean-aggregate: S1 %.3f S12 %.3f drop %.3f'%(a[:,0].mean(),a[:,1].mean(),(a[:,0]-a[:,1]).mean()))
    print('  quad coefficient (k=12) per seed',[round(out['%s/%d/%s'%(cond,s,rd)]['quad_coef'],3) for s in SEEDS],' zero cells',[out['%s/%d/%s'%(cond,s,rd)]['n_zero'] for s in SEEDS], 'min ep area',[np.round(out['%s/%d/%s'%(cond,s,rd)]['min_ep_area'],1).tolist() for s in SEEDS][:1])
json.dump(out,open(OUT+'/loo.json','w'),default=float)
