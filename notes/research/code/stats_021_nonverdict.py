"""021 stats: non-verdict cells table, donor-cluster bootstrap, additivity by readout, norm-matched comparisons, figure."""
import sys; sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
import json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=load_all(); rows=json.load(open(OUT/'stats_cells.json'))
L={(r['cond'],r['seed'],r['ro'],r['lv'],r['k'],r['arm']):r for r in rows}
np.set_printoptions(precision=3,suppress=True)
print('== non-verdict: rel (seed0/1/2) for arms full,B_only,C_only; number shaken')
md=[]
for cond in CONDS:
  for lv in ['a026','a248']:
    for ro in ['rd','rk','rp_all9','rp_ind']:
      for k in [1,4,8,12]:
        f=[L[(cond,s,ro,lv,k,'full')]['rel'] for s in SEEDS]; b=[L[(cond,s,ro,lv,k,'B_only')]['rel'] for s in SEEDS]; c=[L[(cond,s,ro,lv,k,'C_only')]['rel'] for s in SEEDS]
        sh=lambda v: sum(abs(x)>TOL for x in v)
        md.append(f"| {cond} | {lv} | {ro} | {k} | "+' / '.join('%+.3f'%x for x in f)+' | '+' / '.join('%+.4f'%x for x in b)+' | '+' / '.join('%+.3f'%x for x in c)+f' | {sh(b)} | {sh(c)} |')
open(OUT/'stats_nonverdict_table.md','w').write('| cond | level | readout | k | full (s0/s1/s2) | B_only | C_only | B shaken/3 | C shaken/3 |\n|---|---|---|---|---|---|---|---|---|\n'+'\n'.join(md)+'\n')
# counts
for cond in CONDS:
  for lv in ['a026','a248']:
    for arm in ['B_only','C_only','full']:
      v=[L[(cond,s,ro,lv,k,arm)]['rel'] for s in SEEDS for ro in RO for k in [1,4,8,12]]
      v=np.array(v); print(cond,lv,arm,'n=48 cells: shaken',(np.abs(v)>TOL).sum(),' neg<-0.05:',(v<-0.05).sum(),' min %.3f max %.3f'%(v.min(),v.max()))
# a248 detail
print('== a248 full rel range per readout/cond/k')
for cond in CONDS:
  for ro in RO:
    print(cond,ro,{k:np.round([L[(cond,s,ro,'a248',k,'full')]['rel'] for s in SEEDS],3).tolist() for k in [1,4,8,12]})
print('== a026 k1,k4 full')
for cond in CONDS:
  for ro in ['rd','rk']:
    print(cond,ro,{k:np.round([L[(cond,s,ro,'a026',k,'full')]['rel'] for s in SEEDS],3).tolist() for k in [1,4,8,12]})
# donor-cluster bootstrap C_only a026 single_ind
print('== donor-cluster bootstrap (resample distinct donors, keep their items); 2000, seed 77')
rng=np.random.RandomState(77)
for ro,k in [('rd',8),('rd',12),('rk',8),('rk',12)]:
  for s in SEEDS:
    a=A[('single_ind',s)]; m=cellmask(a,'a026',k); don=a['cal__err_ep'][m]; ud=np.unique(don)
    d=a[f'area__{ro}__C_only'][m]-a[f'area__{ro}__base'][m]; b=a[f'area__{ro}__base'][m]
    ds=np.array([d[don==u].sum() for u in ud]); bs=np.array([b[don==u].sum() for u in ud])
    ix=rng.randint(0,len(ud),size=(2000,len(ud)))
    x=ds[ix].sum(1)/bs[ix].sum(1); lo,hi=ci(x)
    print(ro,k,s,'rel %.3f  donor-cluster CI [%.3f, %.3f]  (n donors %d)  episode CI [%.3f,%.3f]'%(ds.sum()/bs.sum(),lo,hi,len(ud),L[('single_ind',s,ro,'a026',k,'C_only')]['lo'],L[('single_ind',s,ro,'a026',k,'C_only')]['hi']))
# additivity by readout
print('== additivity max|full-(B+C)| by readout, lv')
for ro in RO:
  for lv in ['a026','a248']:
    v=[abs(L[(c,s,ro,lv,k,'full')]['rel']-L[(c,s,ro,lv,k,'B_only')]['rel']-L[(c,s,ro,lv,k,'C_only')]['rel']) for c in CONDS for s in SEEDS for k in [1,4,8,12]]
    print(ro,lv,'max %.4f mean %.4f'%(max(v),np.mean(v)))
# norm-matched: B_x2 vs C_x0.5
print('== norm-matched: mean per-item delta-norm-sum; B_x2 vs C_x0.5 (single_ind a026 k8/k12) rel')
cnt=0;tot=0;rowsn=[]
for ro in ['rd','rk']:
  for k in [8,12]:
    for s in SEEDS:
      a=A[('single_ind',s)]; m=cellmask(a,'a026',k)
      nB2=a['dnorm_sum__B_x2'][m].mean(); nC5=a['dnorm_sum__C_x0.5'][m].mean(); nF=a['dnorm_sum__full'][m].mean()
      rB2=L[('single_ind',s,ro,'a026',k,'B_x2')]['rel']; rC5=L[('single_ind',s,ro,'a026',k,'C_x0.5')]['rel']
      rowsn.append((ro,k,s,nB2/nF,nC5/nF,rB2,rC5)); tot+=1; cnt+= (nB2>nC5 and rC5>rB2)
      print(ro,k,s,'norm/full: B_x2 %.2f C_x0.5 %.2f | rel B_x2 %+.4f C_x0.5 %+.4f'%(nB2/nF,nC5/nF,rB2,rC5))
print('cells with B_x2 norm > C_x0.5 norm and C_x0.5 rel > B_x2 rel:',cnt,'/',tot)
print('C_x0.5 shaken in',sum(abs(r[6])>TOL for r in rowsn),'/12; B_x2 shaken in',sum(abs(r[5])>TOL for r in rowsn),'/12')
# multi (b) verdict-like counts, and C_x2, C_x0.5 counts for all single_ind a026 verdict cells
for arm in ['B_x0.5','B_x2','C_x0.5','C_x2','perm','gauss','own']:
    v=[L[('single_ind',s,ro,'a026',k,arm)]['rel'] for ro in ['rd','rk'] for k in [8,12] for s in SEEDS]
    print('single_ind verdict cells arm',arm,'shaken',sum(abs(x)>TOL for x in v),'/12  range %.3f..%.3f'%(min(v),max(v)))
    v=[L[('multi_60_ind_160',s,ro,'a026',k,arm)]['rel'] for ro in ['rd','rk'] for k in [8,12] for s in SEEDS]
    print('  (b) multi arm',arm,'shaken',sum(abs(x)>TOL for x in v),'/12  range %.3f..%.3f'%(min(v),max(v)))
# figure
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
xs=[];lab=[]
i=0
for ro in ['rd','rk']:
  for k in [8,12]:
    for s in SEEDS:
      for arm,col,off in [('B_only','tab:blue',-0.15),('C_only','tab:red',0.15)]:
        r=L[('single_ind',s,ro,'a026',k,arm)]; ax[0].errorbar(i+off,r['rel'],yerr=[[r['rel']-r['lo']],[r['hi']-r['rel']]],fmt='o',color=col,ms=4,capsize=2)
      lab.append(f'{ro}\nk{k}\ns{s}'); i+=1
ax[0].axhline(TOL,ls='--',c='k');ax[0].axhline(-TOL,ls='--',c='k');ax[0].axhline(0,c='gray',lw=.5)
ax[0].set_xticks(range(12));ax[0].set_xticklabels(lab,fontsize=6);ax[0].set_ylabel('rel_change (episode-cluster 95% CI)');ax[0].set_title('12 verdict cells: B_only (blue), C_only (red)');ax[0].set_yscale('symlog',linthresh=0.1)
arms=['B_only','B_x0.5','B_x2','C_only','C_x0.5','C_x2','perm','gauss','own','full']
data=[[L[('single_ind',s,ro,'a026',k,arm)]['rel'] for ro in ['rd','rk'] for k in [8,12] for s in SEEDS] for arm in arms]
ax[1].boxplot(data,labels=arms);ax[1].axhline(TOL,ls='--',c='k');ax[1].axhline(-TOL,ls='--',c='k');ax[1].set_yscale('symlog',linthresh=0.1);ax[1].tick_params(axis='x',labelsize=7,rotation=45);ax[1].set_title('arms over the 12 verdict cells (single_ind a026)')
plt.tight_layout();plt.savefig(OUT/'stats_verdict_cells.png',dpi=130)
