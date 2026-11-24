"""Shared loaders for the 020 stats review (read-only on experiment files). numpy only (lab07 env)."""
import json, numpy as np
ROOT = '/home/jaekyungkim/mylab'
EXP = ROOT + '/experiments/020_spatial_drift'
CACHE = '/home/jaekyungkim/mylab_cache/exp020/main_dl/x'
OUT = EXP + '/analysis'
LEVELS = ['a026', 'a040', 'a060', 'a080', 'ind', 'a125', 'a160', 'a200', 'a248']
RATIO = dict(a026=0.259, a040=0.399, a060=0.599, a080=0.801, ind=1.0, a125=1.249, a160=1.6, a200=2.0, a248=2.479)
READS = ['rd', 'rp_all9', 'rk']          # judged readouts (RD, RP, RK)
CONDS = ['single_ind', 'multi_60_ind_160']
SEEDS = [0, 1, 2]
E = 900
lidx = np.repeat(np.arange(9), 100)
rank = np.tile(np.arange(100), 9)
fold = rank % 2

def results():
    return json.load(open(EXP + '/results.json'))

def cov_eval():
    c = np.load(CACHE + '/main/cov.npy', mmap_mode='r')
    return np.asarray(c[900:1800], np.float32)          # (900,13,196)

def real_area():
    return cov_eval().sum(-1).astype(np.float64) * 256.0   # (900,13)

def npz(cond, seed):
    z = np.load('%s/results/main/extract/exp002_%s_s%d.npz' % (CACHE, cond, seed))
    return {k: z[k] for k in z.files}

def prep_meta():
    return json.load(open(CACHE + '/main/prep_meta.json'))
