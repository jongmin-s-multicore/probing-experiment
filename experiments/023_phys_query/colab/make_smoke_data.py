"""LOCAL helper (CPU, reads ~/cloth_sim, writes a tarball; no Drive, no Colab). Builds smoke_inputs023.tar with
  cloth_sim/<split>/metadata.pt (FULL metadata of the 3 training splits and 9 test splits: the base run's action statistics need all 900 training episodes' actions)
  cloth_sim/<split>/<first N videos>  (N = 16 for the 3 training splits, 3 for the 9 test splits)
  dinowm/train_runs/outputs/exp002_multi_60_ind_160_s0/{hydra.yaml,train_manifest.json,checkpoints/model_latest.pth}   (copied from --ckpt-root, read only)
usage: python make_smoke_data.py --data ~/cloth_sim --ckpt-root <dir containing exp002_multi_60_ind_160_s0> --out ~/mylab_cache/exp023/smoke_inputs023.tar
NOT RUN by the experimenter (needs the 002 checkpoint, which is only on Drive)."""
import argparse
import os
import tarfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/cloth_sim'))
    ap.add_argument('--ckpt-root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    lv_train = ['a060', 'ind', 'a160']
    lv_all = ['a026', 'a040', 'a060', 'a080', 'ind', 'a125', 'a160', 'a200', 'a248']
    jobs = [('%s_train' % l, 16) for l in lv_train] + [('%s_test' % l, 3) for l in lv_all]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.out, 'w') as tf:
        for sp, n in jobs:
            d = Path(a.data) / sp
            meta = torch.load(d / 'metadata.pt', map_location='cpu', weights_only=True)
            tf.add(d / 'metadata.pt', arcname='cloth_sim/%s/metadata.pt' % sp)
            for e in meta[:n]:
                nm = Path(e['video_path']).name
                tf.add(d / nm, arcname='cloth_sim/%s/%s' % (sp, nm))
        r = Path(a.ckpt_root) / 'exp002_multi_60_ind_160_s0'
        for f in ('hydra.yaml', 'train_manifest.json', 'checkpoints/model_latest.pth'):
            tf.add(r / f, arcname='dinowm/train_runs/outputs/exp002_multi_60_ind_160_s0/%s' % f)
    print('wrote', a.out, os.path.getsize(a.out))


if __name__ == '__main__':
    main()
