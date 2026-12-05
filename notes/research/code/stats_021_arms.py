"""021 stats: arm comparison, normalization, additivity, non-verdict cells, seed/outliers."""
import sys; sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
import json, itertools
A=load_all(); rows=json.load(open(OUT/'stats_cells.json'))
L={(r['cond'],r['seed'],r['ro'],r['lv'],r['k'],r['arm']):r for r in rows}
np.set_printoptions(precision=4,suppress=True)
# 1. error norm per patch in B vs C, and norm share
print('== error norm: mean per-patch norm B vs C, share ==')
for cond in CONDS:
  for s in SEEDS:
    a=A[(cond,s)]
    for lv in ['a026']:
      for k in [1,4,8,12]:
        m=cellmask(a,lv,k); en=a['err_norm'][m].astype(float); mB=a['mask_B'][m]; mC=a['mask_C'][m]
        nb=(en*mB).sum()/mB.sum(); nc=(en*mC).sum()/mC.sum()
        shC=(en*mC).sum()/en.sum(); shCsq=((en**2)*mC).sum()/(en**2).sum()
        print(cond,s,lv,'k',k,'nB %.1f nC %.1f ratio C/B %.2f  shareC L2 %.3f sq %.3f  patches B %.1f C %.1f'%(nb,nc,nc/nb,shC,shCsq,mB.sum(1).mean(),mC.sum(1).mean()))
# 2. normalized: rel change per unit delta-norm sum (ratio of sums) for single_ind a026 RD/RK k8,k12
def norm_eff(a,cond,s,ro,lv,k,arm):
    m=cellmask(a,lv,k); d=a[f'area__{ro}__{arm}'][m]-a[f'area__{ro}__base'][m]; dn=a[f'dnorm_sum__{arm}'][m]
    return d.sum()/a[f'area__{ro}__base'][m].sum(), dn.sum()/m.sum(), d.sum()/dn.sum()
print('== normalized (area change per unit total delta L2 norm sum; units: px per norm) single_ind a026 ==')
tab=[]
for ro in ['rd','rk','rp_all9']:
  for k in [8,12]:
    for s in SEEDS:
      a=A[('single_ind',s)]
      r={'ro':ro,'k':k,'s':s}
      for arm in ARMS:
        rc,dn,e=norm_eff(a,'single_ind',s,ro,'a026',k,arm); r[arm]=(rc,dn,e)
      tab.append(r)
      print(ro,k,s,' '.join('%s:%+.3f(n%.0f,e%.2f)'%(arm,r[arm][0],r[arm][1],r[arm][2]) for arm in ['full','B_only','C_only','perm','gauss','own','B_x2','C_x0.5','C_x2']))
# 3. B_x2 / maximum |B| across all
print('== max |rel| B arms over all cells a026 single_ind, all readouts')
for arm in ['B_only','B_x0.5','B_x2']:
    v=[(abs(r['rel']),r['ro'],r['seed'],r['k']) for r in rows if r['cond']=='single_ind' and r['lv']=='a026' and r['arm']==arm]
    print(arm,max(v))
for arm in ['B_only','B_x0.5','B_x2']:
    v=[(abs(r['rel']),r['cond'],r['ro'],r['seed'],r['lv'],r['k']) for r in rows if r['arm']==arm]
    print('ALL',arm,max(v))
# 4. additivity: full vs B+C (rel changes)
print('== additivity: rel(full) vs rel(B)+rel(C) ; a026 ; both conds')
for cond in CONDS:
  for ro in ['rd','rk','rp_all9','rp_ind']:
    for lv in ['a026','a248']:
      for k in [1,4,8,12]:
        f=np.array([L[(cond,s,ro,lv,k,'full')]['rel'] for s in SEEDS]);b=np.array([L[(cond,s,ro,lv,k,'B_only')]['rel'] for s in SEEDS]);c=np.array([L[(cond,s,ro,lv,k,'C_only')]['rel'] for s in SEEDS])
        if cond=='single_ind' and lv=='a026' and ro in('rd','rk') and k in(8,12): print(cond,ro,lv,k,'full',f,'B+C',b+c,'diff',f-b-c)
allf=[];allbc=[]
for cond in CONDS:
  for ro in RO:
    for lv in ['a026','a248']:
      for k in [1,4,8,12]:
        for s in SEEDS:
          allf.append(L[(cond,s,ro,lv,k,'full')]['rel']); allbc.append(L[(cond,s,ro,lv,k,'B_only')]['rel']+L[(cond,s,ro,lv,k,'C_only')]['rel'])
allf=np.array(allf);allbc=np.array(allbc)
print('all 288 cells: max|full-(B+C)|',np.abs(allf-allbc).max(),' max|full-C|',max(abs(L[(c,s,ro,lv,k,'full')]['rel']-L[(c,s,ro,lv,k,'C_only')]['rel']) for c in CONDS for s in SEEDS for ro in RO for lv in['a026','a248'] for k in[1,4,8,12]))
# 5. perm / gauss / own / scales
print('== arms (single_ind a026 k12 RD/RK), rel_change by seed')
for ro in ['rd','rk','rp_all9','rp_ind']:
  for k in [8,12]:
    for arm in ['full','C_only','perm','gauss','own','C_x0.5','C_x2','B_x2']:
      print(ro,k,arm,np.array([L[('single_ind',s,ro,'a026',k,arm)]['rel'] for s in SEEDS]),'| multi:',np.array([L[('multi_60_ind_160',s,ro,'a026',k,arm)]['rel'] for s in SEEDS]))
