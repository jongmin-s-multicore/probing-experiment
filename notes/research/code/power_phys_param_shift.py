# power calc for exp 011 planning (paired t, exact sign test, ratio-of-denominator instability sim)
import numpy as np
from scipy import stats
from scipy.optimize import brentq
class _TP:
    def power(self,d,n,alpha):
        df=n-1;c=stats.t.ppf(1-alpha/2,df);nc=d*np.sqrt(n)
        return 1-stats.nct.cdf(c,df,nc)+stats.nct.cdf(-c,df,nc)
    def solve_power(self,d=None,nobs=None,power=0.8,alpha=0.05):
        if d is None: return brentq(lambda x:self.power(x,nobs,alpha)-power,0.01,10)
        n=2
        while self.power(d,n,alpha)<power: n+=1
        return n
tp=_TP()
print("paired t power (two-sided) by dz, n, alpha")
for alpha in (0.05,0.05/3,0.05/6):
    for n in (10,20,30,50):
        print(f"alpha={alpha:.4f} n={n}", {d:round(tp.power(d,n,alpha),2) for d in (0.5,0.8,1.0,1.5)})
print("n needed for 80% power")
for alpha in (0.05,0.05/3):
    print(alpha,{d:int(np.ceil(tp.solve_power(d,power=0.8,alpha=alpha))) for d in (0.5,0.8,1.0,1.5)})
# min detectable dz at n=10, 80% power
for alpha in (0.05,0.05/3):
    print("MDE dz n=10 alpha",round(alpha,4), round(tp.solve_power(nobs=10,power=0.8,alpha=alpha),2))
# exact sign test n=10: min two-sided p
print("sign test n=10 all same dir p=",2*0.5**10, " 9/10 p=",2*(1+10)*0.5**10)
# Wilcoxon signed rank min two-sided p n=10
print("wilcoxon min p n=10", 2/2**10)
# regret denominator instability: R=(E-Ed)/(Ea-Ed), per-instance, Ed~noisy, Ea-Ed small
rng=np.random.default_rng(0)
def sim(gap_mean,sd,n=10,reps=20000):
    # E_demo ~ N(0.3,0.15) clipped>0 per-instance; E_agn = E_demo + gap ; E = E_demo + 0.5*gap (true R=0.5) + noise sd
    out_mean=[];out_ratio=[]
    for _ in range(reps):
        Ed=np.abs(rng.normal(0.3,0.15,n))
        gap=rng.normal(gap_mean,sd,n)
        Ea=Ed+gap
        E=Ed+0.5*gap+rng.normal(0,0.1,n)
        R=(E-Ed)/(Ea-Ed)
        out_mean.append(R.mean())
        out_ratio.append((E-Ed).mean()/(Ea-Ed).mean())
    a=np.array(out_mean);b=np.array(out_ratio)
    q=lambda x:np.percentile(x,[2.5,50,97.5]).round(2)
    return q(a),q(b)
for gm,sd in ((0.6,0.2),(0.3,0.2),(0.15,0.2)):
    print("gap mean",gm,"sd",sd,"mean-of-ratios CI/median",sim(gm,sd)[0],"ratio-of-means",sim(gm,sd)[1])
