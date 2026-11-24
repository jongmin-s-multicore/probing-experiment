import json, numpy as np, sys
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
o=json.load(open(OUT+'/recompute_S.json'))
print('S1, S12, drop [CI] ol_feedback, per cond/readout/seed')
for cond in CONDS:
  for rd in ['rd','rp_all9','rp_ind','rk']:
    for s in SEEDS:
      v=o['%s/%d/%s/ol_feedback'%(cond,s,rd)]
      print(cond[:6],rd,s,'S1 %.3f S12 %.3f drop %.3f CI [%.3f,%.3f]'%(v['S'][0],v['S'][11],v['drop'],*v['ci_exact']))
print()
print('modes (mean over seeds) S1,S12 per cond/readout')
for cond in CONDS:
  for rd in ['rd','rp_all9','rk']:
    for mode in ['ol_feedback','ol_reset','tf1','noise','persistence','real_tokens']:
      k='%s/0/%s/%s'%(cond,rd,mode)
      if k not in o: continue
      S1=np.mean([o['%s/%d/%s/%s'%(cond,s,rd,mode)]['S'][0] for s in SEEDS]); S12=np.mean([o['%s/%d/%s/%s'%(cond,s,rd,mode)]['S'][11] for s in SEEDS])
      print(cond[:6],rd,mode,'S1 %.3f S12 %.3f drop %.3f'%(S1,S12,S1-S12))
