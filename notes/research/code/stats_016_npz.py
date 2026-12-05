"""016 stats: recompute D_S1 / D_S2 from results/s1_sse.npz, s2_sse.npz (no refit). Output: analysis/stats_016_npz.txt, analysis/per_level_D.csv, analysis/fig_*.png"""
import sys, json, numpy as np
EXP='/home/jaekyungkim/mylab/experiments/016_size_static_history/'
sys.path.insert(0, EXP+'src')
from exp016 import lib as L
R=json.load(open(EXP+'results.json'))
rows=json.load(open('/home/jaekyungkim/mylab_cache/exp016/meta/rows.json'))
test=rows[900:]
levels=['a026','a040','a060','a080','ind','a125','a160','a200','a248']
lv=np.array([levels.index(r['level']) for r in test]); s=np.array([r['nominal_log_area'] for r in test])
assert (lv==np.repeat(np.arange(9),100)).all()
z1=np.load(EXP+'results/s1_sse.npz'); z2=np.load(EXP+'results/s2_sse.npz')
out=[]
def P(*a):
    t=' '.join(str(x) for x in a); print(t); out.append(t)
sst1=L.sst_ep(s,4); sst2=L.sst_ep(s,1)
ix=L.strat_boot_indices(lv,2000,16100)
def exc(nm,p='lolo',w='late',sel=None):
    a,b=z1[f'{nm}|{w}|{p}|sse_M'],z1[f'{nm}|{w}|{p}|sse_M_sz']
    if sel is None: return (a.sum()-b.sum())/sst1.sum()
    return (a[sel].sum()-b[sel].sum())/sst1[sel].sum()
P('== S1 reproduce (lolo, late)')
D={}
for k in range(3):
    D[k]=exc(f'pred_b_s{k}')-exc(f'pred_rand_s{k}')
    P('seed',k,'excess_b %.5f excess_rand %.5f D %.5f'%(exc(f'pred_b_s{k}'),exc(f'pred_rand_s{k}'),D[k]))
Dm=np.mean(list(D.values())); P('D_S1 mean %.5f  (results.json %.5f)'%(Dm,R['s1']['verdict']['D_S1']))
def bt(nm,ix):
    a,b=z1[f'{nm}|late|lolo|sse_M'],z1[f'{nm}|late|lolo|sse_M_sz']
    return (a[ix].sum(1)-b[ix].sum(1))/sst1[ix].sum(1)
bD=np.mean([bt(f'pred_b_s{k}',ix)-bt(f'pred_rand_s{k}',ix) for k in range(3)],0)
P('stratified-episode boot CI %s (results %.5f %.5f); boot sd %.5f; frac boot>=0.03: %.4f'%(np.round(L.ci_of(bD,.95),5),R['s1']['verdict']['ci_lo'],R['s1']['verdict']['ci_hi'],bD.std(),(bD>=.03).mean()))
# unstratified episode bootstrap
rng=np.random.RandomState(1); ix_u=rng.randint(0,900,size=(2000,900))
bU=np.mean([bt(f'pred_b_s{k}',ix_u)-bt(f'pred_rand_s{k}',ix_u) for k in range(3)],0)
P('unstratified episode boot CI',np.round(L.ci_of(bU,.95),5))
# level (cluster) bootstrap: resample the 9 levels
rng=np.random.RandomState(2); 
def lvl_boot(f,n=4000):
    out=[]
    for _ in range(n):
        ls=rng.randint(0,9,9); sel=np.concatenate([np.where(lv==l)[0] for l in ls]); out.append(f(sel))
    return np.array(out)
Dsel=lambda sel: np.mean([exc(f'pred_b_s{k}',sel=sel)-exc(f'pred_rand_s{k}',sel=sel) for k in range(3)])
bL=lvl_boot(Dsel); P('level-cluster bootstrap (9 levels redrawn, no refit) CI',np.round(L.ci_of(bL,.95),5),' sd %.5f'%bL.std())
# per-level D, jackknife
P('\nper-level D (mean over seeds): SSE gain (M -> M+sz) summed in that level / SST of the level-block; and leave-one-level-out jackknife of D')
pl=[]
for j in range(9):
    sel=lv==j; dj=Dsel(sel)
    jk=Dsel(lv!=j)
    # contribution to numerator in pooled R2 units
    num=np.mean([( (z1[f'pred_b_s{k}|late|lolo|sse_M'][sel].sum()-z1[f'pred_b_s{k}|late|lolo|sse_M_sz'][sel].sum())-(z1[f'pred_rand_s{k}|late|lolo|sse_M'][sel].sum()-z1[f'pred_rand_s{k}|late|lolo|sse_M_sz'][sel].sum()))/sst1.sum() for k in range(3)])
    pl.append((levels[j],dj,jk,num)); P('%s  D_within_level %.4f  D_without_level %.5f  contrib_to_pooled_D %.5f'%(levels[j],dj,jk,num))
P('sum of contribs %.5f'%sum(x[3] for x in pl))
open(EXP+'analysis/per_level_D.csv','w').write('level,D_within_level,D_without_level,contrib\n'+'\n'.join('%s,%.6f,%.6f,%.6f'%x for x in pl))
# seed-level t interval
from math import sqrt
d=np.array(list(D.values())); se=d.std(ddof=1)/sqrt(3); P('\nseed-level: mean %.5f sd %.5f se %.5f; t(2) 95%% CI [%.5f, %.5f]'%(d.mean(),d.std(ddof=1),se,d.mean()-4.303*se,d.mean()+4.303*se))
P('threshold 0.03 is %.1f boot-SD / %.1f seed-SE above D'%((0.03-Dm)/bD.std(),(0.03-Dm)/se))
# other protocols
for p in ('group_cv','train3'):
    dd=[exc(f'pred_b_s{k}',p)-exc(f'pred_rand_s{k}',p) for k in range(3)]; P(p,'D per seed',np.round(dd,5),'mean %.5f'%np.mean(dd))
# relative size
eb=np.mean([exc(f'pred_b_s{k}') for k in range(3)]); er=np.mean([exc(f'pred_rand_s{k}') for k in range(3)])
M=1-z1['enc_dino|late|lolo|sse_M'].sum()/sst1.sum()
P('\nR2(M) %.4f; ceiling headroom 1-R2(M)=%.4f; excess_b %.4f excess_rand %.4f enc_dino %.4f enc_rand %.4f'%(M,1-M,eb,er,exc('enc_dino'),exc('enc_rand')))
P('D / excess_b = %.3f ; D / headroom = %.3f ; (excess_b - excess_rand)/(headroom-excess_rand)=%.3f'%(Dm/eb,Dm/(1-M),Dm/(1-M-er)))
P('headroom after random-init predictor: %.4f; so threshold 0.03 = %.1f%% of remaining headroom'%(1-M-er,100*.03/(1-M-er)))
P('pred_rand - enc_dino excess diffs per seed',[round(exc(f'pred_rand_s{k}')-exc('enc_dino'),5) for k in range(3)], ' pred_b - enc_dino',[round(exc(f'pred_b_s{k}')-exc('enc_dino'),5) for k in range(3)])
# pixel16 per level
P('\n== pixel16 baseline by level (lolo late): excess contribution (SSE_M - SSE_M_sz)/SST_total, and excess excluding a248 / a248+a026')
for j in range(9):
    sel=lv==j; P(levels[j],'%.4f'%exc('pixel16',sel=sel),' (own-level R2-units)')
P('pooled %.4f; excluding a248 %.4f; excluding a248,a200 %.4f; excluding a026,a248 %.4f'%(exc('pixel16'),exc('pixel16',sel=lv!=8),exc('pixel16',sel=(lv<7)),exc('pixel16',sel=(lv>0)&(lv<8))))
for nm in ('pred_b_s0','pred_rand_s0','enc_rand','actions'):
    P(nm,'excl a248 %.4f'%exc(nm,sel=lv!=8))
# early window
for k in range(3): P('early b seed',k,'excess %.4f'%exc(f'pred_b_s{k}',w='early'),'D early (b-rand) %.5f'%(exc(f'pred_b_s{k}',w='early')-exc(f'pred_rand_s{k}',w='early')))
# S2
P('\n== S2 reproduce (lolo)')
def r2(nm): return L.r2_from(z2[nm],sst2)
def g(fs,r=64,tagH='H4'): return r2(f'{fs}|{tagH}|lolo|r{r}|sse')-r2(f'{fs}|H1|lolo|r{r}|sse')
for r in (32,64,128): P('r',r,'gain dino %.4f mask %.4f D %.4f'%(g('dino',r),g('mask',r),g('dino',r)-g('mask',r)))
ix2=L.strat_boot_indices(lv,2000,16200)
def gb(fs,r=64): return L.boot_r2(z2[f'{fs}|H4|lolo|r{r}|sse'],sst2,ix2)-L.boot_r2(z2[f'{fs}|H1|lolo|r{r}|sse'],sst2,ix2)
b2=gb('dino')-gb('mask'); P('D_S2 boot CI',np.round(L.ci_of(b2,.95),5),'(results %.5f %.5f) sd %.5f'%(R['s2']['verdict']['ci_lo'],R['s2']['verdict']['ci_hi'],b2.std()))
for r in (32,128):
    b=gb('dino',r)-gb('mask',r); P('  r',r,'CI',np.round(L.ci_of(b,.95),5))
# residual-variance (relative) gains
for fs in ('dino','rand','mask'):
    a1,a4=1-r2(f'{fs}|H1|lolo|r64|sse'),1-r2(f'{fs}|H4|lolo|r64|sse'); P(fs,'resid var H1 %.4f H4 %.4f relative reduction %.3f'%(a1,a4,1-a4/a1))
# per level
P('per-level D_S2 contribution (pooled units) and within-level gains')
for j in range(9):
    sel=lv==j
    f=lambda fs: (z2[f'{fs}|H1|lolo|r64|sse'][sel].sum()-z2[f'{fs}|H4|lolo|r64|sse'][sel].sum())/sst2.sum()
    P(levels[j],'dino gain %.4f mask gain %.4f D %.4f'%(f('dino'),f('mask'),f('dino')-f('mask')))
def D2sel(sel):
    f=lambda fs: (z2[f'{fs}|H1|lolo|r64|sse'][sel].sum()-z2[f'{fs}|H4|lolo|r64|sse'][sel].sum())/sst2[sel].sum()
    return f('dino')-f('mask')
for j in range(9): P('  without',levels[j],'D_S2 %.4f'%D2sel(lv!=j))
rng=np.random.RandomState(3); bl=[]
for _ in range(4000):
    ls=rng.randint(0,9,9); sel=np.concatenate([np.where(lv==l)[0] for l in ls]); bl.append(D2sel(sel))
P('D_S2 level-cluster bootstrap CI',np.round(L.ci_of(np.array(bl),.95),4))
# power: smallest detectable under boot sd
for nm,sd in (('S1 boot sd',bD.std()),('S1 seed-level se',se),('S2 boot sd',b2.std())):
    P(nm,'%.5f  -> 80%% power (one-sided .025) MDE = %.4f'%(sd,(1.96+0.84)*sd))
open(EXP+'analysis/stats_016_npz.txt','w').write('\n'.join(out))
