import json,csv,numpy as np,sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
o=json.load(open(OUT+'/recompute_S.json'))
# Fig1: S_k curves
fig,ax=plt.subplots(2,3,figsize=(14,7),sharey=True)
col=dict(ol_feedback='C3',tf1='C0',persistence='C2',real_tokens='k',noise='C1')
for i,cond in enumerate(CONDS):
  for j,rd in enumerate(READS):
    a=ax[i,j]
    for mode in ['ol_feedback','tf1','persistence','real_tokens','noise']:
      key='%s/0/%s/%s'%(cond,rd,mode)
      if key not in o: continue
      S=np.array([[o['%s/%d/%s/%s'%(cond,s,rd,mode)]['S'][k] for k in range(12)] for s in SEEDS])
      a.plot(range(1,13),S.mean(0),color=col[mode],label=mode)
      if mode=='ol_feedback':
        for s in range(3): a.plot(range(1,13),S[s],color=col[mode],alpha=.3,lw=.8)
    a.axhline(0,c='gray',lw=.5); a.set_title('%s / %s'%(cond,rd)); a.set_xlabel('k')
    if j==0: a.set_ylabel('S_k')
ax[0,0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT+'/stats_S_curves.png',dpi=110); plt.close()
# Fig2: C3 relative change per cell
rows=list(csv.DictReader(open(OUT+'/c3_cells.csv')))
fig,ax=plt.subplots(1,3,figsize=(14,4),sharey=True)
for j,rd in enumerate(READS):
  for L,mk in [('a026','o'),('a248','s')]:
    for ci,cond in enumerate(CONDS):
      xs=[];ys=[]
      for r in rows:
        if r['rd']==rd and r['level']==L and r['cond']==cond: xs.append(int(r['k'])+0.3*ci+0.1*int(r['seed'])); ys.append(float(r['rel']))
      ax[j].scatter(xs,ys,marker=mk,c='C%d'%ci,s=25,label='%s %s'%(L,cond[:6]))
  ax[j].axhspan(-.1,.1,color='g',alpha=.15); ax[j].set_yscale('symlog',linthresh=0.1); ax[j].set_title('C3 rel. area change, '+rd); ax[j].set_xlabel('k')
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT+'/stats_C3_cells.png',dpi=110); plt.close()
# Fig3: level-mean predicted vs real area at k=12 (log-log), ol_feedback
R=results(); real=real_area()
fig,ax=plt.subplots(1,3,figsize=(14,4.2))
for j,rd in enumerate(READS):
  for ci,cond in enumerate(CONDS):
    for s in SEEDS:
      z=npz(cond,s); p=np.array([z['area__%s__ol_feedback'%rd][lidx==l,11].mean() for l in range(9)]); r=np.array([real[lidx==l,12].mean() for l in range(9)])
      ax[j].plot(r,p,'-o',c='C%d'%ci,alpha=.6,ms=3,label=cond[:6] if s==0 else None)
  ax[j].plot(r,r,'k--',lw=.7); ax[j].set_xscale('log'); ax[j].set_yscale('log'); ax[j].set_title('%s k=12 level mean area'%rd); ax[j].set_xlabel('real area (px)')
ax[0].legend(); plt.tight_layout(); plt.savefig(OUT+'/stats_loglog_k12.png',dpi=110); plt.close()
# Fig4: C2 ratios
rows2=list(csv.DictReader(open(OUT+'/c2_cells.csv')))
fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for i,L in enumerate(['a248','a026']):
  for j,rd in enumerate(READS):
    v=[float(r['ratio']) for r in rows2 if r['rd']==rd and r['level']==L and r['k']=='all']
    ax[i].scatter([j]*len(v),v,c='C%d'%j)
  ax[i].axhspan(.8,1.2,color='g',alpha=.15); ax[i].set_xticks(range(3)); ax[i].set_xticklabels(READS); ax[i].set_title('C2 ratio, '+L+(' (erase)' if L=='a248' else ' (fill)'))
plt.tight_layout(); plt.savefig(OUT+'/stats_C2_ratios.png',dpi=110); plt.close()
print('figs done')
