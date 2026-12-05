"""021 stats: where do the area changes occur (RK/RP per-patch scores): real cloth of the item at frame k, C ring (non-cloth), B."""
import sys; sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
import json
cov=np.load('/home/jaekyungkim/mylab_cache/exp021/main_dl/x/main/cov.npy',mmap_mode='r')
A=load_all(); out={}
for cond in CONDS:
  for s in SEEDS:
    a=A[(cond,s)]
    for lv in ['a248','a026']:
      for k in [1,4,8,12]:
        m=np.where(cellmask(a,lv,k))[0]
        itemcloth=np.stack([np.asarray(cov[a['cal__ep'][i],k],np.float32)>0.5 for i in m])   # item real cloth at frame k
        anycloth=np.stack([np.asarray(cov[a['cal__ep'][i],k],np.float32)>0 for i in m])
        Cm=a['mask_C'][m]; Bm=a['mask_B'][m]
        rec=dict(n_cloth=float(itemcloth.sum(1).mean()), n_C=float(Cm.sum(1).mean()), n_B=float(Bm.sum(1).mean()),
                 cloth_in_C_frac=float((itemcloth&Cm).sum()/max(1,itemcloth.sum())),
                 cloth_in_B_patches=float((itemcloth&Bm).sum(1).mean()))
        for ro in ['rk','rp_all9']:
            sb=a[f'score__{ro}__base'][m].astype(np.float64)
            for arm in ['full','B_only','C_only']:
                d=a[f'score__{ro}__{arm}'][m].astype(np.float64)-sb
                if ro=='rk': d=d*256  # area units
                tot=d.sum()
                rec[f'{ro}_{arm}_dsum']=float(tot)
                rec[f'{ro}_{arm}_d_cloth']=float(d[itemcloth].sum()); rec[f'{ro}_{arm}_d_ringC']=float(d[Cm&~itemcloth].sum()); rec[f'{ro}_{arm}_d_B']=float(d[Bm].sum())
            rec[f'{ro}_base_sum_cloth']=float((sb*(256 if ro=='rk' else 1))[itemcloth].sum()); rec[f'{ro}_base_sum_all']=float((sb*(256 if ro=='rk' else 1)).sum())
        out[f'{cond}/s{s}/{lv}/k{k}']=rec
json.dump(out,open(OUT/'stats_spatial.json','w'),indent=1)
# print RK summary for a026 single_ind
for key,r in out.items():
    if key.startswith('single_ind') and '/a026/' in key and key.endswith(('k8','k12')):
        print(key,{k:round(v,2) for k,v in r.items() if k in('n_cloth','n_C','n_B','cloth_in_C_frac','cloth_in_B_patches','rk_base_sum_all','rk_base_sum_cloth','rk_full_dsum','rk_full_d_cloth','rk_full_d_ringC','rk_full_d_B','rk_C_only_dsum','rk_C_only_d_B','rk_B_only_dsum')})
