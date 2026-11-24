"""(3) C2 analysis: ratios per readout/model/level/k, linear fit read-vs-true per item, dependence on n_replaced, bias direction. Output analysis/c2_fit.json"""
import json, numpy as np, sys, csv
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R=results()
rows=list(csv.DictReader(open(OUT+'/c2_cells.csv')))
print('C2 ratio (sum read change / sum true change), all-k, per model: [a248 erase | a026 fill]; band [0.8,1.2]')
for rd in READS:
  for cond in CONDS:
    v=[]
    for L in ['a248','a026']:
      v.append('/'.join('%.2f'%float(r['ratio']) for r in rows if r['rd']==rd and r['cond']==cond and r['level']==L and r['k']=='all'))
    print(rd,cond[:6],'a248:',v[0],' a026:',v[1])
print('\nby k (mean over 6 models of ratio)')
for rd in READS:
  for L in ['a248','a026']:
    print(rd,L,[round(np.mean([float(r['ratio']) for r in rows if r['rd']==rd and r['level']==L and r['k']==str(k)]),2) for k in [1,4,8,12]])
print('\nwhich models/readouts pass C2 per level')
for rd in READS:
  for L in ['a248','a026']:
    pas=[(r['cond'][:3],r['seed']) for r in rows if r['rd']==rd and r['level']==L and r['k']=='all' and 0.8<=float(r['ratio'])<=1.2]
    print(rd,L,len(pas),'/6',pas)
# per-item regression
print('\nper-item regression read = a + b*true ; also share of items with read/true in band, n_replaced')
fit={}
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']; dT=z['cal__dA_true']; nrp=z['cal__n_replaced']; nrg=z['cal__n_region']
    for rd in READS:
      d=z['cal__A_c2__'+rd]-z['cal__A0__'+rd]
      for L in ['a248','a026']:
        q=lv==L
        b,a=np.polyfit(dT[q],d[q],1)
        res=d[q]-(a+b*dT[q])
        fit['%s/%d/%s/%s'%(cond,s,rd,L)]=dict(slope=float(b),intercept=float(a),resid_sd=float(res.std()),corr=float(np.corrcoef(dT[q],d[q])[0,1]),
            mean_true=float(dT[q].mean()),mean_read=float(d[q].mean()),n_rep_mean=float(nrp[q].mean()),n_region_mean=float(nrg[q].mean()),n_zero_true=int((np.abs(dT[q])<1).sum()))
for L in ['a248','a026']:
  print(L)
  for rd in READS:
    for cond in CONDS:
      v=[fit['%s/%d/%s/%s'%(cond,s,rd,L)] for s in SEEDS]
      print(' ',rd,cond[:6],'slope',[round(x['slope'],2) for x in v],'intercept px',[round(x['intercept']) for x in v],'corr',[round(x['corr'],2) for x in v],'mean true px',[round(x['mean_true']) for x in v],'n_rep',[round(x['n_rep_mean'],1) for x in v],'n_region',[round(x['n_region_mean'],1) for x in v])
json.dump(fit,open(OUT+'/c2_fit.json','w'))
# how does ratio depend on k and the true change size? (ratio for items with big vs small change, per readout pooled across models)
print('\nPooled across 6 models: bias by tercile of |true|')
for rd in READS:
  for L in ['a248','a026']:
    T=[];D=[]
    for cond in CONDS:
      for s in SEEDS:
        z=npz(cond,s); lv=z['cal__level'].astype(str); q=lv==L
        T.append(z['cal__dA_true'][q]); D.append((z['cal__A_c2__'+rd]-z['cal__A0__'+rd])[q])
    T=np.concatenate(T);D=np.concatenate(D)
    qs=np.quantile(np.abs(T),[0,1/3,2/3,1]); out=[]
    for i in range(3):
      m=(np.abs(T)>=qs[i])&(np.abs(T)<=qs[i+1]); out.append('%.2f'%(D[m].sum()/T[m].sum()))
    print(rd,L,'ratio by |true| tercile (small->large):',out,'; quantiles px',np.round(qs).tolist())
