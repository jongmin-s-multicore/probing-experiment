"""015 stats review: recompute verdict numbers from results.json and parts/*.json; reference-point analysis."""
import json, numpy as np, itertools
R='/home/jaekyungkim/mylab/experiments/015_size_interchange/'
r=json.load(open(R+'results.json'))
fit=r['fit']['pairs']; pairs=list(fit)
S=r['stage1']['conditions']
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)
# 1 gate table
P('== gate / geometry per directed pair')
P('pair cos20 sd min | copy_through_real | fakeNM_ct mean sd | |shift|/|d| frob | unscaled/real')
for p in pairs:
    f=fit[p]; P(p, round(f['d_split_half_cosine_mean20'],3), round(f['d_split_half_cosine_sd20'],3), round(f['d_split_half_cosine_min20'],3),'|',round(f['copy_through_real'],3),'|',round(f['copy_through_fake_normmatched_mean'],3),round(f['copy_through_fake_normmatched_sd'],3),'|',round(f['shift_frob']/f['d_frob'],2), round(f['fake_unscaled_over_real_frob'],3))
# 2 recompute verdict metric: mean over pairs of diff_normmatched, per seed/cond/kind
P('\n== recompute gated mean diff_normmatched (mean over 6 pair diffs) vs stored')
tab={}
for cond in S:
    for s in '012':
        for kind in ['trained','random_init']:
            k=S[cond]['seeds'][s][kind]
            m=np.mean([k['pairs'][p]['diff_normmatched']['point'] for p in pairs])
            mv=np.mean([k['pairs'][p]['moved']['point'] for p in pairs])
            fk=np.mean([k['pairs'][p]['fake_normmatched_mean']['point'] for p in pairs])
            rd=np.mean([k['pairs'][p]['rand_mean']['point'] for p in pairs])
            tab[(cond,s,kind)]=(m,mv,fk,rd)
            P(cond,s,kind,'recomp diff=%.4f stored=%.4f | moved=%.4f fakeNM=%.4f rand=%.4f'%(m,k['gated_mean']['diff_normmatched']['point'],mv,fk,rd))
# 3 verdict criteria recompute
b=[tab[('multi_60_ind_160',s,'trained')][0] for s in '012']; a=[tab[('single_ind',s,'trained')][0] for s in '012']
P('\nseed-mean (b)=%.4f (a)=%.4f diff b-a=%.4f; seed sd b=%.4f a=%.4f'%(np.mean(b),np.mean(a),np.mean(b)-np.mean(a),np.std(b,ddof=1),np.std(a,ddof=1)))
ci=[(S['multi_60_ind_160']['seeds'][s]['trained']['gated_mean']['diff_normmatched']['ci_lo'],S['multi_60_ind_160']['seeds'][s]['trained']['gated_mean']['diff_normmatched']['ci_hi']) for s in '012']
P('b CIs',ci)
# 4 reference-point: moved vs -copy_through_real (predictor ignores shift => moved = -ct)
P('\n== moved vs -copy_through_real (pure "ignore the shift" prediction), per pair')
P('pair  -ct  | b-trained s0,s1,s2 | a-trained | b-randinit s0 | ratio moved/-ct (b mean over seeds)')
rows=[]
for p in pairs:
    ct=-fit[p]['copy_through_real']
    bt=[S['multi_60_ind_160']['seeds'][s]['trained']['pairs'][p]['moved']['point'] for s in '012']
    at=[S['single_ind']['seeds'][s]['trained']['pairs'][p]['moved']['point'] for s in '012']
    br=[S['multi_60_ind_160']['seeds'][s]['random_init']['pairs'][p]['moved']['point'] for s in '012']
    ar=[S['single_ind']['seeds'][s]['random_init']['pairs'][p]['moved']['point'] for s in '012']
    rows.append((p,ct,bt,at,br,ar))
    P(p,'%.3f'%ct,'|',np.round(bt,3),'|',np.round(at,3),'|',np.round(br,3),np.round(ar,3),'| %.3f'%(np.mean(bt)/ct))
ct=np.array([x[1] for x in rows]); bm=np.array([np.mean(x[2]) for x in rows]); am=np.array([np.mean(x[3]) for x in rows]); brm=np.array([np.mean(x[4]) for x in rows])
P('corr(-ct, b moved) across 6 pairs = %.4f; corr with a = %.4f; corr with rand-init = %.4f'%(np.corrcoef(ct,bm)[0,1],np.corrcoef(ct,am)[0,1],np.corrcoef(ct,brm)[0,1]))
P('implied "gain" g=1-moved/(-ct) (fraction of shift copied through along d): b %s a %s rand %s'%(np.round(1-bm/ct,3),np.round(1-am/ct,3),np.round(1-brm/ct,3)))
# 5 trained vs random-init, and (b)-(a) per pair per seed
P('\n== (b)-(a) trained diff_normmatched per pair per seed, and trained - random_init')
for p in pairs:
    d=[S['multi_60_ind_160']['seeds'][s]['trained']['pairs'][p]['diff_normmatched']['point']-S['single_ind']['seeds'][s]['trained']['pairs'][p]['diff_normmatched']['point'] for s in '012']
    P(p,'b-a per seed',np.round(d,4))
P('trained-minus-random-init gated diff, per cond/seed:')
for cond in S:
    P(cond,[round(tab[(cond,s,'trained')][0]-tab[(cond,s,'random_init')][0],4) for s in '012'])
# 6 fake spread
P('\n== comparator spread (b seed0): per pair fake_normmatched repeat sd vs moved CI')
for p in pairs:
    k=S['multi_60_ind_160']['seeds']['0']['trained']['pairs'][p]
    P(p,'moved %.3f [%.3f,%.3f]'%(k['moved']['point'],k['moved']['ci_lo'],k['moved']['ci_hi']),'fakeNM mean %.3f sd_rep %.3f range[%.2f,%.2f]'%(k['fake_normmatched_repeat_means']['mean'],k['fake_normmatched_repeat_means']['sd'],k['fake_normmatched_repeat_means']['min'],k['fake_normmatched_repeat_means']['max']),'rand %.3f'%k['rand_mean']['point'],'resp %.1f'%k['resp']['point'], 'shift_frob %.1f'%fit[p]['shift_frob'])
# 7 a-trained vs a-random
P('\n== moved relative to the S->T / T->S symmetry')
for p in pairs:
    pass
open('/home/jaekyungkim/mylab/experiments/015_size_interchange/analysis/stats_015_recompute.txt','w').write('\n'.join(out))
