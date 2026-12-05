"""002 results.json q1.cells: R2 of log_nominal_area_ratio readout: dino vs random-init vs mask baseline vs shuffle (train-window 'all')."""
import json
r=json.load(open('/home/jaekyungkim/mylab/experiments/002_single_size_sweep/results.json'))
c=r['q1']['cells']
for tw in ['early','late','all']:
    print('test window',tw)
    for k in c:
        t,p,e,trw,tew=k.split('|')
        if t=='log_nominal_area_ratio' and trw=='all' and tew==tw:
            print('  %-14s %-5s'%(p,e),{s:(round(c[k][s]['r2']['point'],3),[round(x,3) for x in c[k][s]['r2']['ci95_episode_bootstrap']]) for s in ['interp','extrap','trained','all'] if c[k].get(s)})
