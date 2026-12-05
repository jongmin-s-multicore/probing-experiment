"""Reference numbers for size_explicit design. Run: ~/miniconda3/envs/lab05/bin/python notes/research/code/stats_size_explicit_refs.py
Sources: experiments/001 results.json across_seeds.baseline_single.metrics ; 006 results.json E/C/F ; 015 results.json stage1 ; 004 results/depth_r2.csv"""
import json,numpy as np,statistics as st
R='/home/jaekyungkim/mylab/experiments/'
r=json.load(open(R+'001_size_collapse_diagnosis/results.json'))
m=r['across_seeds']['baseline_single']['metrics']
lv=['a026','a040','a060','a080','ind','a125','a160','a200','a248']
for k in (12,):
    sl=[];ratio={l:[] for l in lv}
    for s in '012':
        ol=np.array([m[f'diagnose/area/groups/{l}/by_k/{k}/ol/mean']['by_seed'][s] for l in lv])
        re=np.array([m[f'diagnose/area/groups/{l}/by_k/{k}/real/mean']['by_seed'][s] for l in lv])
        for l,x in zip(lv,ol/re): ratio[l].append(x)
        sl.append(np.polyfit(np.log(re),np.log(ol),1)[0])
    print('001 single_ind open-loop k=%d: slope log(ol area) on log(real area) per seed'%k,np.round(sl,3),'mean %.3f sd %.3f'%(np.mean(sl),np.std(sl,ddof=1)))
    for l in lv:
        v=np.array(ratio[l]); lr=np.log(v); print('  ',l,'ratio per seed',np.round(v,3),'mean %.3f sd %.3f  sd(log)=%.3f'%(v.mean(),v.std(ddof=1),lr.std(ddof=1)))
# 006: per-seed step-12 rollout R2 (unseen) for b and a, Welch / exact perm
E=json.load(open(R+'006_size_readout_reanalysis/results.json'))['E']['per_run']
for c in ['multi_60_ind_160','single_ind']:
    v=[E[f'exp002_{c}_s{s}']['r2|rollout|unseen'][-1] for s in range(3)]
    print('006 E',c,'step12 rollout R2 unseen per seed',np.round(v,4),'sd %.4f'%np.std(v,ddof=1))
