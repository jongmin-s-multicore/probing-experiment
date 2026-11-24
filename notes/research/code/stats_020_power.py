import csv,json,numpy as np,sys,math
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R=results()
print('validity table (C1,C2,C3 pass) per cond/seed/readout')
for cond in CONDS:
  for rd in READS+['rp_ind']:
    print(cond[:6],rd,[ ''.join('1' if R['models'][cond][str(s)]['calibration'][rd][c] else '0' for c in ('c1_pass','c2_pass','c3_pass')) for s in SEEDS])
rows=list(csv.DictReader(open(OUT+'/c3_cells.csv')))
print('\nfail count by level,k (all 3 readouts x 6 models = 18 cells each)')
for L in ['a026','a248']:
  print(L,{k:sum(1 for r in rows if r['level']==L and int(r['k'])==k and r['pass_']=='False') for k in [1,4,8,12]})
print('\ncell bootstrap SE of rel (a248 / a026), median by k')
for L in ['a248','a026']:
  for k in [1,4,8,12]:
    se=[(float(r['hi'])-float(r['lo']))/3.92 for r in rows if r['level']==L and int(r['k'])==k]
    print(L,k,'median SE %.3f'%np.median(se),'median abs rel %.3f'%np.median([abs(float(r['rel'])) for r in rows if r['level']==L and int(r['k'])==k]))
# probability all 24 cells pass for a zero-bias readout, using each cell's bootstrap SE (normal approx)
def Phi(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
print('\nIf true C3 bias were exactly 0 in every cell, P(all 24 cells of a model within +-0.1) using observed cell SEs:')
for rd in READS:
  for cond in CONDS:
    for s in SEEDS[:1]:
      p=1
      for r in rows:
        if r['rd']==rd and r['cond']==cond and int(r['seed'])==s:
          se=(float(r['hi'])-float(r['lo']))/3.92; p*=(2*Phi(0.1/se)-1)
      print(rd,cond[:6],'seed',s,'P(all pass | zero bias) ~ %.3f'%p)
print('\nIf true bias were b (relative) in all a248 cells and 0 in a026 cells: not computed (see text)')
# share of 'a026' tolerance in px
print('\nTolerance 10%% of a026 base area in patch equivalents (256 px): median A0_mean %.0f px -> tol %.2f patches'%(np.median([float(r['A0_mean']) for r in rows if r['level']=='a026']),0.1*np.median([float(r['A0_mean']) for r in rows if r['level']=='a026'])/256))
