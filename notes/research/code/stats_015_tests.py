"""015 stats: seed-level tests, reference-point model moved ~ (1-g)*(-ct), figure. Reads results.json only."""
import json, numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/jaekyungkim/mylab/experiments/015_size_interchange/'
r=json.load(open(R+'results.json')); S=r['stage1']['conditions']; fit=r['fit']['pairs']; pairs=list(fit)
def gm(c,s,k,key='diff_normmatched'): return S[c]['seeds'][s][k]['gated_mean'][key]['point']
b=np.array([gm('multi_60_ind_160',s,'trained') for s in '012']); a=np.array([gm('single_ind',s,'trained') for s in '012'])
rb=np.array([gm('multi_60_ind_160',s,'random_init') for s in '012']); ra=np.array([gm('single_ind',s,'random_init') for s in '012'])
def tci(x,lev=0.9):
    m=x.mean(); se=x.std(ddof=1)/np.sqrt(len(x)); t=stats.t.ppf(0.5+lev/2,len(x)-1); return m,m-t*se,m+t*se
print('b seed-mean, 90%% t-CI over 3 seeds: %.4f [%.4f, %.4f]'%tci(b))
print('a seed-mean: %.4f [%.4f, %.4f]'%tci(a))
d=b-a; print('b-a per seed',np.round(d,4),'mean %.4f 90%%CI [%.4f,%.4f]'%tci(d),'paired t p=%.3f'%stats.ttest_1samp(d,0).pvalue,'dz=%.2f'%(d.mean()/d.std(ddof=1)))
d2=b-rb; print('b trained - b random_init per seed',np.round(d2,4),'mean %.4f [%.4f,%.4f]'%tci(d2),'p=%.3f'%stats.ttest_1samp(d2,0).pvalue)
d3=a-ra; print('a trained - a random_init',np.round(d3,4),'mean %.4f [%.4f,%.4f]'%tci(d3),'p=%.3f'%stats.ttest_1samp(d3,0).pvalue)
print('random-init b-a per seed',np.round(rb-ra,6))
print('relative size (b-a)/b = %.3f%%'%(100*d.mean()/b.mean()))
# per-pair, trained (b) over seeds vs random init (b): fraction of pair-seed cells where trained < random
cnt=0;tot=0
for p in pairs:
    for s in '012':
        t=S['multi_60_ind_160']['seeds'][s]['trained']['pairs'][p]['moved']['point']; q=S['multi_60_ind_160']['seeds'][s]['random_init']['pairs'][p]['moved']['point']
        cnt+= t<q; tot+=1
print('(b) pair-seed cells where trained moved < random-init moved: %d/%d'%(cnt,tot))
# null model: moved = (1-g)(-ct); fake-swap moved vs (1-g_hat)(-ct_fake)
g=[];
for p in pairs:
    ct=fit[p]['copy_through_real']; mv=np.mean([S['multi_60_ind_160']['seeds'][s]['trained']['pairs'][p]['moved']['point'] for s in '012'])
    g.append(1+mv/ct)   # moved = (1-g)(-ct) -> g = 1 - moved/(-ct)
g=np.array(g); print('implied g (b trained), per pair',np.round(g,3),'mean %.3f'%g.mean())
# predicted fake mean/sd under same g: (1-g)*(-ct_fake)
for p,gi in zip(pairs,g):
    f=fit[p]; k=S['multi_60_ind_160']['seeds']['0']['trained']['pairs'][p]['fake_normmatched_repeat_means']
    print(p,'predicted fake mean %.3f sd %.3f | observed (s0) mean %.3f sd %.3f'%((1-gi)*(-f['copy_through_fake_normmatched_mean']),(1-gi)*f['copy_through_fake_normmatched_sd'],k['mean'],k['sd']))
# real ct in units of fake ct sd
for p in pairs:
    f=fit[p]; print(p,'real ct %.2f = %.1f sd of normmatched fake ct'%(f['copy_through_real'],(f['copy_through_real']-f['copy_through_fake_normmatched_mean'])/f['copy_through_fake_normmatched_sd']))
# the comparator uncertainty: SE of 20-repeat mean, mean over 6 pairs (upper bound, assume independent)
sds=[S['multi_60_ind_160']['seeds']['0']['trained']['pairs'][p]['fake_normmatched_repeat_means']['sd'] for p in pairs]
print('comparator-mean SE (indep. upper-ish) %.4f ; if fully correlated %.4f'%(np.sqrt(sum(x**2 for x in sds))/6/np.sqrt(20), np.mean(sds)/np.sqrt(20)))
v=r['verdict']; print(json.dumps(v['cond4_every_gated_pair_both_directions_positive_in_b'])); print(json.dumps(v['per_seed_b']))
# figure
fig,ax=plt.subplots(1,2,figsize=(11,4))
x=np.arange(6); w=0.2
for i,(lab,cond,kind) in enumerate([('b trained','multi_60_ind_160','trained'),('a trained','single_ind','trained'),('random-init','multi_60_ind_160','random_init')]):
    ys=np.array([[S[cond]['seeds'][s][kind]['pairs'][p]['moved']['point'] for p in pairs] for s in '012'])
    ax[0].bar(x+(i-1)*w,ys.mean(0),w,yerr=ys.std(0,ddof=1) if kind=='trained' else None,label=lab)
ax[0].plot(x,[-fit[p]['copy_through_real'] for p in pairs],'k_',ms=20,label='-copy_through_real (g=0 ceiling)')
ax[0].set_xticks(x);ax[0].set_xticklabels(pairs,rotation=30,fontsize=7);ax[0].set_ylabel('moved');ax[0].legend(fontsize=7);ax[0].set_title('moved per directed pair (err: seed sd)')
ax[1].bar(['a trained','b trained','a rand','b rand'],[a.mean(),b.mean(),ra.mean(),rb.mean()],yerr=[a.std(ddof=1),b.std(ddof=1),0,0]);ax[1].scatter(['a trained']*3,a,c='k',s=10);ax[1].scatter(['b trained']*3,b,c='k',s=10)
ax[1].axhline(0.10,ls='--',c='r');ax[1].set_title('verdict metric (diff vs norm-matched fake), threshold 0.10');ax[1].set_ylim(1.3,1.6)
plt.tight_layout();plt.savefig(R+'analysis/stats_015_moved.png',dpi=120)
