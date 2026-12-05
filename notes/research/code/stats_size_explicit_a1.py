"""A1 identifiability: how collinear are log mask area and nominal log size in the eval tasks of 010 (area_eval, 900 samples)?
Source: experiments/010_source_separation_ib/results/tasks_ts200{0,1,2}.npz (keys: area_eval [px,bbox_w,bbox_h], s_eval, lvl, kind(0 early,1 late), fpos)
Run: ~/miniconda3/envs/lab05/bin/python notes/research/code/stats_size_explicit_a1.py
"""
import numpy as np
root='/home/jaekyungkim/mylab/experiments/010_source_separation_ib/results/'
def r2(y,X):
    X=np.c_[np.ones(len(y)),X]; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b
    return 1-e@e/((y-y.mean())@(y-y.mean())), b
for ts in (2000,2001,2002):
    z=np.load(root+f'tasks_ts{ts}.npz',allow_pickle=True)
    a=np.log(np.maximum(z['area_eval'][:,0],1)); s=z['s_eval']; lvl=z['lvl']; kind=z['kind']; fp=z['fpos']
    print(f'--- ts{ts} n={len(s)}')
    for name,m in [('all',np.ones(len(s),bool)),('early',kind==0),('late',kind==1)]:
        aa,ss,ll=a[m],s[m],lvl[m]
        # within-level variance of log area, between-level
        mu=np.array([aa[ll==l].mean() for l in range(9)]); 
        within=np.mean([(aa[ll==l]-mu[l]).var() for l in range(9)]); between=aa.var()-within
        sd_w=np.sqrt(within)
        # R2 of s on log area (1 feature)
        R,b=r2(ss,aa[:,None])
        # R2 of log area on s
        Ra,_=r2(aa,ss[:,None])
        # resid sd of area given s vs spacing of level means
        # adjacent-level gap in mean log area
        order=np.argsort([ss[ll==l].mean() for l in range(9)]); gaps=np.diff(mu[order])
        print(f'{name:5s} R2(s~log area)={R:.3f}  R2(log area~s)={Ra:.3f}  within-level SD(log area)={sd_w:.3f}  total SD={aa.std():.3f}  ICC={between/aa.var():.3f}  min/median adj-level gap={gaps.min():.3f}/{np.median(gaps):.3f}  corr(s,a)^2={np.corrcoef(ss,aa)[0,1]**2:.3f}')
    # within-level slope: does area residual (from level mean) carry any size info? by construction no (s const within level); report within-level corr with frame position (area change over time)
    # level-wise early->late change in log area
    ch=[a[(lvl==l)&(kind==1)].mean()-a[(lvl==l)&(kind==0)].mean() for l in range(9)]
    print('late-early mean log-area change by level (a026..a248 order of lvl idx):',np.round(ch,3))
    # nested: s ~ level means only (9 discrete) is perfect; partial R2 of log area beyond ``level'' is zero by construction

# ---- extra: VIF, area-matched cross-level pairs, power of partial-R2 test (ts2000 eval samples; identical across ts files)
print('\n=== VIF / matched pairs / power ===')
z=np.load(root+'tasks_ts2000.npz',allow_pickle=True)
F=np.log(np.maximum(z['area_eval'],1)); a=F[:,0]; s=z['s_eval']; lvl=z['lvl']; kind=z['kind']
rng=np.random.default_rng(0)
for name,m in [('early',kind==0),('late',kind==1),('all',np.ones(len(s),bool))]:
    R=np.corrcoef(s[m],a[m])[0,1]**2
    # 5-feature mask baseline as in 002 probes.mask_baseline_features
    A=z['area_eval'][m]; X=np.c_[np.log(np.maximum(A[:,0],1)),np.log(np.maximum(A[:,1],1)),np.log(np.maximum(A[:,2],1)),np.log(np.maximum(A[:,1]*A[:,2],1)),A[:,0]/np.maximum(A[:,1]*A[:,2],1)]
    R5,_=r2(s[m],X)
    print(f'{name}: R2(s~a)={R:.3f} VIF={1/(1-R):.1f} ; R2(s~5 mask feats, in-sample)={R5:.3f}; resid SD of s given a={np.sqrt(1-R)*s[m].std():.3f}')
    # area-matched cross-level pairs: |dlog a|<0.1 and level index (by size order) differing >=2
    order=np.argsort([s[lvl==l].mean() for l in range(9)]); rank=np.empty(9,int); rank[order]=np.arange(9)
    rk=rank[lvl[m]]; am=a[m]; n=0; n_adj=0
    idx=np.arange(m.sum())
    d=np.abs(am[:,None]-am[None,:])<0.1
    dr=np.abs(rk[:,None]-rk[None,:])
    n=np.triu(d&(dr>=2),1).sum(); n_adj=np.triu(d&(dr==1),1).sum(); n_all=np.triu(np.ones_like(d),1).sum()
    print(f'   area-matched (|d log area|<0.1) pairs: size-rank gap>=2: {n}, gap==1: {n_adj}, of {n_all} total pairs')
# power: y = bA*a_std + bS*s_std + noise ; test s coefficient given a (partial F). simulate with real covariates, noise sd chosen so total R2 of y ~ 0.8
def power(m,partial_r2,n_sim=2000,alpha=0.05,cluster=False):
    from math import erf
    X=np.c_[np.ones(m.sum()),(a[m]-a[m].mean())/a[m].std(),(s[m]-s[m].mean())/s[m].std()]
    # noise variance so that partial R2 of s = target: partial R2 = bS^2*SSs|a /(bS^2*SSs|a + sigma^2*(n-3)) approx
    ss_s_a=np.sum((X[:,2]-X[:,1:2]@np.linalg.lstsq(X[:,1:2],X[:,2],rcond=None)[0])**2)
    bS=1.0; sigma2=bS**2*ss_s_a*(1-partial_r2)/partial_r2/(m.sum()-3)
    # t-test p via normal approx on SE
    XtXi=np.linalg.inv(X.T@X); se=np.sqrt(sigma2*XtXi[2,2]); z_=bS/se
    # power ~ P(|N(z_,1)|>1.96)
    from scipy.stats import norm
    return 1-norm.cdf(1.96-z_)+norm.cdf(-1.96-z_), se
for name,m in [('early',kind==0),('late',kind==1),('all',np.ones(len(s),bool))]:
    print(name,[(pr,round(power(m,pr)[0],3)) for pr in (0.005,0.01,0.02,0.05)],' (iid-sample power; episode clustering lowers it; 9 level clusters)')
