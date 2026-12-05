import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
EXP='/home/jaekyungkim/mylab/experiments/016_size_static_history/'
R=json.load(open(EXP+'results.json')); v=R['s1']['verdict']; D=R['s1']['D']
fig,ax=plt.subplots(1,3,figsize=(15,4))
x=[];lab=[]
for i,(p,name) in enumerate([('lolo','lolo'),('group_cv','group_cv'),('train3','train3')]):
    for k in '012':
        r=D[p]['per_seed'][k]; ax[0].errorbar(i+0.15*(int(k)-1),r['D'],yerr=[[r['D']-r['ci_lo']],[r['ci_hi']-r['D']]],fmt='o',color='C%d'%int(k))
    ax[0].plot([i-.3,i+.3],[D[p]['D_mean_over_seeds']]*2,'k-')
ax[0].axhline(0.03,color='r',ls='--'); ax[0].axhline(0,color='gray'); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['lolo','group_cv','train3']); ax[0].set_title('D_S1 per seed, episode-boot CI (threshold 0.03 red)')
b=v['baselines_excess_r2']; names=['pred_b(mean)','pred_rand','enc_dino','enc_rand','pixel16*','actions','early_b']
vals=[D['lolo']['excess_b_mean'],b['pred_rand'],R['s1']['D_encoder_level_descriptive']['excess_dino'],b['enc_rand'],b['pixel16'],b['actions'],b['early_window_b']]
ax[1].bar(range(7),vals); ax[1].axhline(0.03,color='r',ls='--'); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names,rotation=45,ha='right'); ax[1].set_title('excess R2 (lolo, late); *pixel16 = %.2f (clipped)'%b['pixel16']); ax[1].set_ylim(-0.05,0.12)
s2=R['s2']['D']['lolo']['r2_by_H']
for fs,c in zip(('dino','rand','mask'),('C0','C1','C2')): ax[2].plot([1,2,4],[s2[fs][str(h)] for h in (1,2,4)],'o-',color=c,label=fs)
ax[2].set_xlabel('H'); ax[2].set_ylabel('R2 (lolo)'); ax[2].legend(); ax[2].set_title('S2: R2 by H (r=64)')
plt.tight_layout(); plt.savefig(EXP+'analysis/fig_016_summary.png',dpi=110)
