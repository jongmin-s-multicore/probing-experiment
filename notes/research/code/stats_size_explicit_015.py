"""015 results.json stage1.conditions.<c>.seeds.<s>.{trained,random_init}.gated_mean.<key>.point : seed-level contrast b vs a, trained vs random-init. (015 not yet reviewed: observations only)"""
import json,numpy as np
from scipy import stats
r=json.load(open('/home/jaekyungkim/mylab/experiments/015_size_interchange/results.json'))
def g(c,kind,key): return np.array([r['stage1']['conditions'][c]['seeds'][s][kind]['gated_mean'][key]['point'] for s in '012'])
for key in ('moved','diff_normmatched'):
    b=g('multi_60_ind_160','trained',key); a=g('single_ind','trained',key); ri=g('multi_60_ind_160','random_init',key)
    t=stats.ttest_ind(b,a,equal_var=False)
    print(key,'b',b.round(4),'a',a.round(4),'b-a mean %.4f'%(b.mean()-a.mean()),'Welch t=%.2f p=%.2f'%(t.statistic,t.pvalue),'| random-init(b arch) %.4f'%ri.mean(),'trained(b)-random %.4f'%(b.mean()-ri.mean()), 'per seed', (b-ri).round(4))
