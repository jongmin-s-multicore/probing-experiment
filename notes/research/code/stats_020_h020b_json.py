import json,numpy as np,sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R=results()
for mode in ['ol_feedback','tf1','noise','persistence']:
 print('=====',mode)
 for cond in CONDS:
  for rd in ['rp_all9','rk']:
    for s in SEEDS:
      g=R['models'][cond][str(s)]['regions'][rd][mode]
      D=g['H020b_differences']; M=g['H020b_matched']
      f=lambda d:'%.3f[%.3f,%.3f]'%(d['mean'],d['lo'],d['hi']) if d['mean'] is not None else 'NA'
      fm=lambda d:'%.3f[%.3f,%.3f] ctrl %.3f'%(d['mean_diff'],d['lo'],d['hi'],d['ctrl_mean']) if d['mean_diff'] is not None else 'NA'
      print(cond[:6],rd,s,'D1',f(D['large_D1']),'D3',f(D['large_D3']),'sD',f(D['small_D']),'|| matched D1',fm(M['large_D1']),'D3',fm(M['large_D3']),'sD',fm(M['small_D']))
