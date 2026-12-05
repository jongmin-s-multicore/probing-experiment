"""A3/A1 headroom with mask-only history features on the 3 training levels (a060, ind, a160), 300 train episodes/level, 8 frames (0-3 early, 8-11 late).
Source: experiments/010_source_separation_ib/results/tasks_ts2000.npz keys area_flat (7200,3 [px,w,h]), lvl_flat (7200,), reshaped (900 eps, 8 frames).
5-fold GroupKFold by episode ridge-free OLS; target = log nominal area (-0.512, 0, 0.470 for a060, ind, a160) -> multi-class here just regress."""
import numpy as np
z=np.load('/home/jaekyungkim/mylab/experiments/010_source_separation_ib/results/tasks_ts2000.npz',allow_pickle=True)
A=z['area_flat'].reshape(900,8,3); L=z['lvl_flat'].reshape(900,8)[:,0]
assert (z['lvl_flat'].reshape(900,8)==L[:,None]).all()
sval={2:-0.51249368,4:0.0,6:0.47000363}; s=np.array([sval[l] for l in L])
la=np.log(np.maximum(A[...,0],1))
print('episodes per level',{l:int((L==l).sum()) for l in (2,4,6)})
for f in range(8): print('fpos',f,'within-level SD log area',np.round([la[L==l,f].std() for l in (2,4,6)],3),'level-mean',np.round([la[L==l,f].mean() for l in (2,4,6)],3))
def feats(idx):
    return np.concatenate([np.c_[np.log(np.maximum(A[:,i,0],1)),np.log(np.maximum(A[:,i,1],1)),np.log(np.maximum(A[:,i,2],1))] for i in idx],1)
def cv_r2(X,y,k=5,seed=0):
    rng=np.random.default_rng(seed); ids=rng.permutation(len(y)); folds=np.array_split(ids,k); pred=np.zeros(len(y))
    for f in folds:
        tr=np.setdiff1d(ids,f); Xt=np.c_[np.ones(len(tr)),X[tr]]; b=np.linalg.lstsq(Xt,y[tr],rcond=None)[0]; pred[f]=np.c_[np.ones(len(f)),X[f]]@b
    return 1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
for name,idx in [('single late frame (fpos7)',[7]),('single early frame (fpos0)',[0]),('late frames 4..7 (4 frames)',[4,5,6,7]),('early 0 + late 7',[0,7]),('all 8 frames',list(range(8)))]:
    print(f'{name:32s} CV R2 (episode-level 5-fold, 3 levels) = {cv_r2(feats(idx),s):.3f}')
# episode bootstrap CI for 1 frame vs history difference
rng=np.random.default_rng(1)
d=[]
for b in range(200):
    ii=rng.integers(0,900,900)
    d.append(cv_r2(feats(list(range(8)))[ii],s[ii])-cv_r2(feats([7])[ii],s[ii]))
print('delta CV R2 (8 frames - 1 late frame) bootstrap mean %.3f 95%% [%.3f,%.3f]'%(np.mean(d),*np.percentile(d,[2.5,97.5])))
