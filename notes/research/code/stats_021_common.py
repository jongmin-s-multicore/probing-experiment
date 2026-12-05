"""021 stats: common loader. Read-only on experiments/021_c3_decompose."""
import json, numpy as np
from pathlib import Path
ROOT = Path('/home/jaekyungkim/mylab')
E = ROOT/'experiments/021_c3_decompose'
OUT = E/'analysis'
CONDS = ['single_ind', 'multi_60_ind_160']
SEEDS = [0, 1, 2]
RO = ['rd', 'rp_all9', 'rp_ind', 'rk']
ARMS = ['full','B_only','C_only','perm','gauss','own','B_x0.5','B_x2','C_x0.5','C_x2']
TOL = 0.1
def load(cond, s):
    z = np.load(E/f'results/main/extract/exp002_{cond}_s{s}.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}
def load_all():
    return {(c, s): load(c, s) for c in CONDS for s in SEEDS}
def rj(): return json.load(open(E/'results.json'))
def cellmask(a, lv, k):
    return (a['cal__level'].astype(str) == lv) & (a['cal__k'] == k)
def rel(a, b): return a.sum()/b.sum() - 1
def boot_idx(n=24, B=2000, seed=20):
    return np.random.RandomState(seed).randint(0, n, size=(B, n))
def ci(x, alpha=0.05):
    return float(np.percentile(x, 100*alpha/2)), float(np.percentile(x, 100*(1-alpha/2)))
