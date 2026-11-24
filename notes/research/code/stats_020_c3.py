"""(2)(3) C3 / C2 structure from per-item calibration arrays in npz. Output analysis/c3_cells.csv, c2_cells.csv, c3_items_summary.json and prints."""
import json, numpy as np, sys, csv
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
R=results(); real=real_area()
rows3=[]; rows2=[]
items={}
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s); lv=z['cal__level'].astype(str); kk=z['cal__k']; dT=z['cal__dA_true']
    for rd in READS:
      A0,A2,A3=z['cal__A0__'+rd],z['cal__A_c2__'+rd],z['cal__A_c3__'+rd]
      for L in ['a248','a026']:
        for k in [1,4,8,12]:
          q=(lv==L)&(kk==k)
          rel=A3[q].sum()/A0[q].sum()-1
          d=A3[q]-A0[q]
          # bootstrap over the 24 items (paired sums)
          rng=np.random.RandomState(1); ix=rng.randint(0,q.sum(),(4000,q.sum()))
          rb=A3[q][ix].sum(1)/A0[q][ix].sum(1)-1
          # leave-top-influence: remove 1 / 3 items with largest |d - 0.0*A0| influence
          infl=np.abs(d-rel*A0[q]*0)  # raw abs change
          o=np.argsort(-np.abs(d)); 
          def rel_wo(n): 
              keep=np.ones(q.sum(),bool); keep[o[:n]]=False; return A3[q][keep].sum()/A0[q][keep].sum()-1
          rows3.append(dict(cond=cond,seed=s,rd=rd,level=L,k=k,A0_sum=A0[q].sum(),A0_mean=A0[q].mean(),dA_mean=d.mean(),rel=rel,lo=np.percentile(rb,2.5),hi=np.percentile(rb,97.5),
                 rel_wo1=rel_wo(1),rel_wo3=rel_wo(3),pass_=abs(rel)<=0.1,
                 n_items_individually_within10=int((np.abs(A3[q]/np.where(A0[q]>0,A0[q],np.nan)-1)<=0.1).sum()),
                 tol_px=0.1*A0[q].mean(),median_abs_d=float(np.median(np.abs(d)))))
      for L in ['a248','a026']:
        q=lv==L
        for k in [1,4,8,12,'all']:
          qq=q if k=='all' else q&(kk==k)
          dr=(A2-A0)[qq]; tr=dT[qq]
          rows2.append(dict(cond=cond,seed=s,rd=rd,level=L,k=k,ratio=dr.sum()/tr.sum(),read=dr.mean(),true=tr.mean(),n=int(qq.sum())))
def wcsv(path, rows):
    keys=list(rows[0].keys()); 
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
wcsv(OUT+'/c3_cells.csv',rows3); wcsv(OUT+'/c2_cells.csv',rows2)
# ---- summary
print('C3 cells total',len(rows3),'fail',sum(not r['pass_'] for r in rows3))
for rd in READS:
    for cond in CONDS:
        rr=[r for r in rows3 if r['rd']==rd and r['cond']==cond]
        print(rd,cond,'fail %d/%d'%(sum(not r['pass_'] for r in rr),len(rr)),
          'a248 fail %d/12'%sum((not r['pass_']) for r in rr if r['level']=='a248'),'a026 fail %d/12'%sum((not r['pass_']) for r in rr if r['level']=='a026'))
print()
print('C3 rel_change per cell (single_ind, seed0..2 as list), * = fail')
for rd in READS:
  for L in ['a248','a026']:
    for cond in CONDS:
      line=[]
      for k in [1,4,8,12]:
        v=[r for r in rows3 if r['rd']==rd and r['level']==L and r['k']==k and r['cond']==cond]
        line.append('k%d '%k+'/'.join('%+.3f%s'%(r['rel'],'*' if not r['pass_'] else '') for r in v))
      print(rd,L,cond[:6],' | '.join(line))
print()
print('Number of seeds-cells per readout failing, plus which seeds-passing cells')
# cells that pass: list
for rd in READS:
    print(rd,'passing cells:',[(r['cond'][:3],r['seed'],r['level'],r['k'],round(r['rel'],3)) for r in rows3 if r['rd']==rd and r['pass_']])
print()
print('median/mean A0 per level (px) and tolerance 10% in px, patches')
for rd in READS:
  for L in ['a248','a026']:
    v=[r for r in rows3 if r['rd']==rd and r['level']==L and r['cond']=='single_ind' and r['seed']==0]
    print(rd,L,'A0_mean',[round(r['A0_mean']) for r in v],'mean dA',[round(r['dA_mean'],1) for r in v],'tol_px',[round(r['tol_px']) for r in v])
print()
# influence
print('failing cells: rel, rel after removing 1 / 3 largest |dA| items; CI excludes band?')
nf=0; flip1=0; flip3=0; ciout=0; ciin=0
for r in rows3:
    if not r['pass_']:
        nf+=1
        if abs(r['rel_wo1'])<=0.1: flip1+=1
        if abs(r['rel_wo3'])<=0.1: flip3+=1
        if r['lo']>0.1 or r['hi']<-0.1: ciout+=1
print('failing',nf,'become pass after dropping top1:',flip1,'top3:',flip3,'CI fully outside band:',ciout)
for rd in READS:
    rr=[r for r in rows3 if not r['pass_'] and r['rd']==rd]
    print(rd,'fail',len(rr),'top1-drop pass',sum(abs(r['rel_wo1'])<=0.1 for r in rr),'top3-drop pass',sum(abs(r['rel_wo3'])<=0.1 for r in rr),'CI outside',sum((r['lo']>0.1 or r['hi']<-0.1) for r in rr))
# near-miss: cells passing but close, and passing but CI crosses
print('passing cells with CI crossing band edge:',sum(1 for r in rows3 if r['pass_'] and (r['hi']>0.1 or r['lo']<-0.1)))
print('failing cells with CI including band-interior (|rel|<=0.1 plausible):',sum(1 for r in rows3 if not r['pass_'] and (r['lo']<=0.1 and r['hi']>=-0.1)))
