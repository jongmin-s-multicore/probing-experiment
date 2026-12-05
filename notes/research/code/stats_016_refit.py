"""016 stats: refit-based checks using exp016.lib (read-only import) and ~/mylab_cache/exp016 (read-only).
 (1) reader/train-set variance of D_S1: bootstrap training episodes (within level) and refit all readers, lolo, late window
 (2) pixel16 diagnostics: reader-only R2 per level, alternative alpha / stage-2 shrink
 (3) S2 capacity variants: no PCA for mask, DINO r sweep, PCA-matched-variance
Output: analysis/stats_016_refit.txt"""
import sys, json, time, numpy as np
EXP='/home/jaekyungkim/mylab/experiments/016_size_static_history/'
sys.path.insert(0, EXP+'src')
from exp016 import base as B, lib as L, stages as S, data as D
cfg=B.load_config(); cfg2=B.load_cfg002(cfg); paths=B.resolve_paths(cfg,cfg2)
reps,seeds,status,meta=S.load_reps(cfg,paths)
ctx=S.Ctx(cfg,cfg2,meta)
out=[]
def P(*a):
    t=' '.join(str(x) for x in a); print(t,flush=True); out.append(t)
alphas=ctx.alphas(); lam2=0.001
fps=ctx.fps(cfg['windows']['late']); sst=L.sst_ep(ctx.s_eval,4)
lv=ctx.lv_eval; levels=ctx.levels
def excess(rep,protos=None,s=None,alph=alphas,lam=lam2):
    pr=L.s1_run(rep,ctx.M5z,ctx.s if s is None else s,protos or ctx.protos['lolo'],ctx.eval_rows,fps,alph,lam)
    e0,e1=L.sse_ep(ctx.s_eval,pr['pm']),L.sse_ep(ctx.s_eval,pr['pmz'])
    return (e0.sum()-e1.sum())/sst.sum(),e0,e1,pr
t0=time.time()
# ---- (1) train-set bootstrap with refit. Resample rows of the training levels inside each fold (with replacement) by resampling the row index list; implemented by
# replacing the fold 'train' rows with bootstrapped rows (inner groups copied accordingly).
def boot_protos(rng):
    out=[]
    for f in ctx.protos['lolo']:
        tr=np.asarray(f['train']); inner=np.asarray(f['inner'])
        sel=np.concatenate([np.where(inner==g)[0][rng.randint(0,(inner==g).sum(),(inner==g).sum())] for g in np.unique(inner)])
        out.append({'train':tr[sel],'test':f['test'],'inner':inner[sel],'tag':f['tag']})
    return out
NB=int(sys.argv[1]) if len(sys.argv)>1 else 20
rng=np.random.RandomState(77)
Dsb=[]; per=[]
for b in range(NB):
    pr=boot_protos(rng)
    d=[]
    for k in range(3):
        eb=excess(reps[f'pred_b_s{k}'],pr)[0]; er=excess(reps[f'pred_rand_s{k}'],pr)[0]
        d.append(eb-er)
    per.append(d); Dsb.append(np.mean(d))
    P('boot-refit %d/%d D per seed %s mean %.5f  (%.0fs)'%(b+1,NB,np.round(d,5),Dsb[-1],time.time()-t0))
Dsb=np.array(Dsb); per=np.array(per)
P('train-bootstrap refit D_S1: mean %.5f sd %.5f min %.5f max %.5f; percentile CI %s; frac>=0.03 %.3f; each-seed >0 in every rep: %s; seed-sd within rep (mean) %.5f'%(Dsb.mean(),Dsb.std(ddof=1),Dsb.min(),Dsb.max(),np.round(np.percentile(Dsb,[2.5,97.5]),5),(Dsb>=.03).mean(),bool((per>0).all()),per.std(1,ddof=1).mean()))
if len(sys.argv)>2 and sys.argv[2]=='boot_only':
    open(EXP+'analysis/stats_016_refit_boot.txt','w').write('\n'.join(out)); sys.exit(0)
# ---- (2) pixel16
P('\n== pixel16 diagnostics (lolo late)')
px=reps['pixel16']
e,e0,e1,pr=excess(px)
P('baseline pipeline excess %.4f'%e)
for j in range(9):
    m=lv==j
    P(levels[j],'reader-only R2 contrib: SSE_sz-alone %.1f vs var-sum %.1f ; excess contrib pooled %.4f'%(L.sse_ep(ctx.s_eval,pr['pz'])[m].sum(),sst[m].sum(),(e0[m].sum()-e1[m].sum())/sst.sum()))
z=pr['pz']
for j in (0,4,7,8):
    m=lv==j; P(' z (reader slope output, held-out) level',levels[j],'mean %.3f sd %.3f   true s %.3f'%(z[m].mean(),z[m].std(),ctx.s_eval[m].mean()))
# in-sample range check: z std of training oof vs test z std is not exposed; instead test forced alpha / shrink
for a in (1e3,1e4,1e5):
    P('pixel16 forced alpha',a,'excess %.4f'%excess(px,alph=[a])[0])
for lam in (1e-3,1.0,100.0,1000.0):
    P('pixel16 stage2 ridge',lam,'excess %.4f'%excess(px,lam=lam)[0])
# pixel16 as pre-standardised by dividing... also dino reference with same variants
P('pred_b_s0 forced alpha 1e5 excess %.4f ; stage2 ridge 100: %.4f'%(excess(reps['pred_b_s0'],alph=[1e5])[0],excess(reps['pred_b_s0'],lam=100.0)[0]))
# ---- (3) S2 capacity variants
P('\n== S2 capacity variants (lolo): R2 for H=1,4 ; D=gain_dino-gain_mask')
s2sst=L.sst_ep(ctx.s_eval,1)
feats={'dino':reps['enc_dino'],'mask':L.mask_poly_frames(ctx.M5z)}
H={1:[11],4:[8,9,10,11]}
def r2s(fs,h,r):
    W=L.window_rep(feats[fs],ctx.fps(H[h]),None)
    pred,dims,al=L.s2_run(W,ctx.s,ctx.protos['lolo'],ctx.eval_rows,r,alphas)
    return L.r2_from(L.sse_ep(ctx.s_eval,pred),s2sst),sorted(set(dims))
res={}
for r in (8,16,20,64,10000):
    row={}
    for fs in ('dino','mask'):
        for h in (1,4):
            row[(fs,h)]=r2s(fs,h,r)
    gd=row[('dino',4)][0]-row[('dino',1)][0]; gm=row[('mask',4)][0]-row[('mask',1)][0]
    P('r=%5d dino H1 %.4f%s H4 %.4f%s | mask H1 %.4f%s H4 %.4f%s | gain dino %.4f mask %.4f D %.4f'%(r,row[('dino',1)][0],row[('dino',1)][1],row[('dino',4)][0],row[('dino',4)][1],row[('mask',1)][0],row[('mask',1)][1],row[('mask',4)][0],row[('mask',4)][1],gd,gm,gd-gm))
open(EXP+'analysis/stats_016_refit.txt','w').write('\n'.join(out))
