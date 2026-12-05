"""004 depth_r2.csv: predictor m=6, linear/new/ALL/late: trained minus random-init R2 per train seed; mask & pixel baselines. NOTE 004 results.json has pilot=true (see reports/004)."""
import csv,collections,statistics as st
rows=list(csv.DictReader(open('/home/jaekyungkim/mylab/experiments/004_depth_truncation/results/depth_r2.csv')))
sel=[r for r in rows if r['probe']=='linear' and r['fit']=='new' and r['level']=='ALL' and r['module']=='predictor' and r['depth']=='6']
for tp in ('early','late'):
  for sp in ('train','interp','extrap','all'):
    d={}
    for ctl in ('real','random_init'):
        by=collections.defaultdict(list)
        for r in sel:
            if r['control']==ctl and r['split']==sp and r['timepoint']==tp: by[r['train_seed']].append(float(r['r2']))
        d[ctl]=[st.mean(by[k]) for k in sorted(by)]
    diff=[a-b for a,b in zip(d['real'],d['random_init'])]
    m=st.mean(diff); s=st.stdev(diff); h=4.3027*s/3**.5
    print(f'{tp:5s} {sp:6s} real {st.mean(d["real"]):.3f} rand {st.mean(d["random_init"]):.3f} diff per seed {[round(x,3) for x in diff]} mean {m:.3f} sd {s:.3f} t-CI95 [{m-h:.3f},{m+h:.3f}]')
