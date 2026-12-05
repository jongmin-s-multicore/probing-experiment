"""Power / MDE / accuracy tables for size_explicit design. Run: ~/miniconda3/envs/lab05/bin/python notes/research/code/stats_size_explicit_power.py
Assumptions are stated in the output; seed SDs are taken from results.json files (see stats_size_explicit.md)."""
import numpy as np, json, itertools
from scipy import stats, optimize
from math import comb
def power_t(delta, n, alpha=0.05, two=True):
    df=2*n-2; nc=delta*np.sqrt(n/2)
    if two: tc=stats.t.ppf(1-alpha/2,df); return 1-stats.nct.cdf(tc,df,nc)+stats.nct.cdf(-tc,df,nc)
    tc=stats.t.ppf(1-alpha,df); return 1-stats.nct.cdf(tc,df,nc)
def mde(n,power=0.8,alpha=0.05,two=True):
    return optimize.brentq(lambda d: power_t(d,n,alpha,two)-power,0.01,20)
print('== MDE in units of the pooled seed SD (equal-variance two-sample t, n per arm) ==')
for n in (3,4,5,6,8,10):
    print(f'n={n}: df={2*n-2}  MDE(80% power, two-sided .05)={mde(n):.2f} SD ; one-sided={mde(n,two=False):.2f} SD ; with Holm alpha=.025 two-sided={mde(n,alpha=.025):.2f} SD ; min exact permutation p one-sided={1/comb(2*n,n):.4f} two-sided={2/comb(2*n,n):.4f}')
print('\n== MDE in metric units for candidate seed SDs (from results.json) ==')
sds={'006 rollout R2 step12 unseen (b) sd':0.0158,'006 rollout R2 step12 unseen (a) sd':0.0168,'006 retrained R2 step12 unseen (b) sd':0.0464,'003 slope_ol k=12 single_a248 sd':0.025,'003 slope_ol k=12 mix_wide sd':0.088,'001 slope_ol k=12 single_ind sd (own calc)':0.067,'015 diff_normmatched trained (b) sd':0.0226,'015 moved trained (b) sd':0.0327}
for k,v in sds.items(): print(f'{k:48s} sd={v:.4f}  MDE n=3: {mde(3)*v:.3f}  n=5: {mde(5)*v:.3f}  n=8: {mde(8)*v:.3f}')
print('\n(note: SD estimated from 3 values has df=2; its 95% CI is [0.52,6.3]x the estimate -> MDE uncertain by that factor)')
lo=np.sqrt(2/stats.chi2.ppf(.975,2)); hi=np.sqrt(2/stats.chi2.ppf(.025,2)); print('sd CI multipliers',round(lo,3),round(hi,2))
print('\n== decoder-collapse: P(>=1 collapsed run among N runs) with p=2/18 (003 had 2 collapsed of 12; 002 6 runs none) ==')
for N in (6,9,12,15): print(N, round(1-(1-2/18)**N,3))
print('\n== A2: pairwise accuracy of picking the right candidate vs required (r-1)*D_eff*T (Gaussian-residual model, equal covariance; ASSUMPTION) ==')
for acc in (0.8,0.9,0.95,0.99):
    z=stats.norm.ppf(acc); need=4*z*z
    print(f'acc={acc}: (r-1)*D_eff*T >= {need:.1f}; for r-1=0.04: D_eff*T>={need/0.04:.0f}; r-1=0.19: {need/0.19:.0f}; r-1=0.46: {need/0.46:.0f}')
print('\n== 013 gate ratios (results.json gate.record.pairs) ==')
r=json.load(open('/home/jaekyungkim/mylab/experiments/013_size_use_erasure/results.json'))
for p in r['gate']['record']['pairs']: print(p['regressor_level'],'->',p['test_level'],'ratio other/same %.3f passes=%s'%(p['ratio_other_over_same'],p['passes']))
print('chance: 9-way 1/9=0.111; 3-way (trained levels) 0.333; pairwise 0.5')
