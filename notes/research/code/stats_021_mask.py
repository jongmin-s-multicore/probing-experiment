"""021 stats: independent recompute of the B/C masks from cov.npy (donor ind episode row = cal__err_row), chessboard dist 2."""
import sys; sys.path.insert(0,'/home/jaekyungkim/mylab/notes/research/code')
from stats_021_common import *
from scipy.ndimage import maximum_filter
cov=np.load('/home/jaekyungkim/mylab_cache/exp021/main_dl/x/main/cov.npy',mmap_mode='r')
a=load('single_ind',0); bad=0; n=0
for i in range(192):
    k=int(a['cal__k'][i]); r=int(a['cal__err_row'][i])
    c=(np.asarray(cov[r,:k+1],np.float32)>0).any(0).reshape(14,14)
    C=maximum_filter(c.astype(np.uint8),size=5,mode='constant',cval=0).astype(bool).reshape(-1)
    bad+=int((C!=a['mask_C'][i]).sum()); n+=1
print('items',n,'mask_C mismatches (patches):',bad)
# are donors ind-level episodes? cov rows range
print('err_row range',a['cal__err_row'].min(),a['cal__err_row'].max(),' item ep range',a['cal__ep'].min(),a['cal__ep'].max())
