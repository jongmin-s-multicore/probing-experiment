"""(7)(8) H020-b independent recomputation: own region labels (bilinear scaling about centroid), Q per episode, D1/D3/small D, matched ID control, patch counts, cross-check with src metrics."""
import numpy as np, sys, json
sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_020_common import *
cov=cov_eval(); R=results(); pm=prep_meta()
G=14
ii,jj=np.meshgrid(np.arange(G)+.5,np.arange(G)+.5,indexing='ij')
def idmap(c,ratio):
    c=c.reshape(G,G).astype(np.float64); t=c.sum()
    if t<=0: return np.zeros((G,G))
    cr,cc=(c*ii).sum()/t,(c*jj).sum()/t; s=np.sqrt(ratio)
    sr=cr+(ii-cr)*s-.5; sc=cc+(jj-cc)*s-.5
    r0=np.floor(sr).astype(int); c0=np.floor(sc).astype(int); fr=sr-r0; fc=sc-c0
    pad=np.zeros((G+2,G+2)); pad[1:-1,1:-1]=c
    def g(r,c_): 
        rr=np.clip(r+1,0,G+1); cc_=np.clip(c_+1,0,G+1); ok=(r>=0)&(r<G)&(c_>=0)&(c_<G)
        return np.where(ok,pad[rr,cc_],0)
    return ((1-fr)*(1-fc)*g(r0,c0)+(1-fr)*fc*g(r0,c0+1)+fr*(1-fc)*g(r0+1,c0)+fr*fc*g(r0+1,c0+1)).reshape(-1)
def labels(c,ratio):
    cl=c>=0.5; idn=(idmap(c,ratio)>=0.5).reshape(-1)
    return np.where(cl,np.where(idn,0,1),np.where(idn,2,3))
def labels_ep(e,ratio): return np.stack([labels(cov[e,k+1].astype(np.float64),ratio) for k in range(12)])   # (12,196)
lev=lambda e: LEVELS[lidx[e]]
# labels for OOD eval eps (big+small) and ind control
big=[e for e in range(E) if lev(e) in ('a200','a248')]; small=[e for e in range(E) if lev(e) in ('a026','a040')]; ind=[e for e in range(E) if lev(e)=='ind']
LAB={e:labels_ep(e,RATIO[lev(e)]) for e in big+small}
CT={(e,lv):labels_ep(e,RATIO[lv]) for e in ind for lv in ('a200','a248','a026','a040')}
# cross-check vs experiment's own labels
sys.path.insert(0,EXP+'/src'); 
try:
    from exp020 import metrics as MT
    bad=0;tot=0
    for e in big[:20]+small[:20]:
        for k in range(12):
            a=MT.region_labels(cov[e,k+1].astype(np.float64),RATIO[lev(e)]); tot+=196; bad+=(a!=LAB[e][k]).sum()
    print('label cross-check vs src metrics.region_labels: mismatches %d / %d patches'%(bad,tot))
except Exception as ex: print('crosscheck skipped',ex)
def Q(ex,lab):          # ex (12,196) lab (12,196) -> (4,) mean over frames of region means; NaN if never nonempty
    out=np.full(4,np.nan)
    for r in range(4):
        m=lab==r; n=m.sum(1); ok=n>0
        if ok.any(): out[r]=np.mean((ex*m).sum(1)[ok]/n[ok])
    return out
# patch counts per region
def counts(labs): return np.mean([[ (l==r).sum(1).mean() for r in range(4)] for l in labs],0)
print('mean patches per region (R1,R2,R2p,R3), averaged over frames and episodes')
for lv in ('a200','a248','a026','a040'):
    es=[e for e in range(E) if lev(e)==lv]
    print(' OOD',lv,np.round(counts([LAB[e] for e in es]),2),' | ind fake',lv,np.round(counts([CT[(e,lv)] for e in ind]),2))
# frames with empty region
def emp(labs,r): return np.mean([ (l==r).sum(1)==0 for l in labs])
print('share of frames with EMPTY region (R1,R2,R2p,R3):')
for lv in ('a200','a248','a026','a040'):
    es=[e for e in range(E) if lev(e)==lv]
    print(' OOD',lv,[round(emp([LAB[e] for e in es],r),3) for r in range(4)],' ind fake',[round(emp([CT[(e,lv)] for e in ind],r),3) for r in range(4)])
# D computation
rng=np.random.RandomState(99)
def ci_mean(x,B=4000):
    x=x[np.isfinite(x)]; b=x[rng.randint(0,len(x),(B,len(x)))].mean(1); return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
def matched(xo,yc,B=4000):
    xo=xo[np.isfinite(xo)]; ok=np.isfinite(yc).any(1); yk=yc[ok]
    bx=xo[rng.randint(0,len(xo),(B,len(xo)))].mean(1); iy=rng.randint(0,len(yk),(B,len(yk))); yy=yk[iy]; c=np.isfinite(yy).sum((1,2)); by=np.nansum(yy,(1,2))/c
    d=bx-by; return xo.mean()-np.nanmean(yk),np.percentile(d,2.5),np.percentile(d,97.5),np.nanmean(yk)
out={}
tau=pm['rp']['all9']
for cond in CONDS:
  for s in SEEDS:
    z=npz(cond,s)
    for rd in ['rp_all9','rk']:
      sc=z['score__%s__ol_feedback'%rd].astype(np.float32); sr=z['score__%s__real'%rd][:,1:].astype(np.float32); ex=sc-sr
      QO={e:Q(ex[e],LAB[e]) for e in big+small}
      QC={(e,lv):Q(ex[e],CT[(e,lv)]) for e in ind for lv in ('a200','a248','a026','a040')}
      d1=np.array([QO[e][0]-QO[e][1] for e in big]); d3=np.array([QO[e][3]-QO[e][1] for e in big]); sd=np.array([QO[e][2]-QO[e][3] for e in small])
      c1=np.array([[QC[(e,lv)][0]-QC[(e,lv)][1] for lv in ('a200','a248')] for e in ind]); c3=np.array([[QC[(e,lv)][3]-QC[(e,lv)][1] for lv in ('a200','a248')] for e in ind]); cs=np.array([[QC[(e,lv)][2]-QC[(e,lv)][3] for lv in ('a026','a040')] for e in ind])
      r=dict(D1=ci_mean(d1),D3=ci_mean(d3),sD=ci_mean(sd),mD1=matched(d1,c1),mD3=matched(d3,c3),msD=matched(sd,cs))
      ref=R['models'][cond][str(s)]['regions'][rd]['ol_feedback']
      r['maxdiff_means']=max(abs(r['D1'][0]-ref['H020b_differences']['large_D1']['mean']),abs(r['D3'][0]-ref['H020b_differences']['large_D3']['mean']),abs(r['sD'][0]-ref['H020b_differences']['small_D']['mean']),
          abs(r['mD1'][0]-ref['H020b_matched']['large_D1']['mean_diff']),abs(r['mD3'][0]-ref['H020b_matched']['large_D3']['mean_diff']),abs(r['msD'][0]-ref['H020b_matched']['small_D']['mean_diff']))
      out['%s/%d/%s'%(cond,s,rd)]=r
      print(cond[:6],s,rd,'D1 %.3f[%.3f,%.3f] D3 %.3f[%.3f,%.3f] sD %.3f[%.3f,%.3f] | matched D1 %.3f[%.3f,%.3f] D3 %.3f[%.3f,%.3f] sD %.3f[%.3f,%.3f] | max|mean diff vs json| %.1e'%(*r['D1'],*r['D3'],*r['sD'],*r['mD1'][:3],*r['mD3'][:3],*r['msD'][:3],r['maxdiff_means']))
json.dump(out,open(OUT+'/h020b_recompute.json','w'),default=float)
