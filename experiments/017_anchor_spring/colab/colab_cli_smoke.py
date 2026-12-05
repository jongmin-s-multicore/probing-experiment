"""Driver for the approved GPU smoke (hypotheses.md 017 'GPU 승인'): (A) tracks --max-episodes 4, (B) stage1 7 variants x 5 steps x 3 episodes. NOT RUN YET (session creation was denied).
Usage (from a machine with the colab CLI), no git push needed:
  colab new -s exp017 --gpu L4
  colab upload -s exp017 code017.tgz /content/code017.tgz ; colab upload -s exp017 data017.tgz /content/data017.tgz     # tarballs of the local working tree / local cloth_sim subset (sha256 recorded)
  colab exec -s exp017 -f colab/colab_cli_smoke.py                                                                        # this file
  colab download -s exp017 /content/out017.tgz ; colab stop -s exp017
The data come from the local copy of the same dataset (the Drive mount command is interactive and cannot be driven by the CLI)."""
import os, subprocess, sys, tarfile, hashlib, json, time

def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()

R = '/content/mylab017'; EXP = R + '/experiments/017_anchor_spring'; VENV = '/content/venv017'; PY = VENV + '/bin/python'
if not os.path.isdir(R):
    with tarfile.open('/content/code017.tgz') as tf:
        tf.extractall('/content')
    with tarfile.open('/content/data017.tgz') as tf:
        tf.extractall('/content')
with open('/content/code017.tgz', 'rb') as fc, open('/content/data017.tgz', 'rb') as fd, open('/content/tgz_sha.json', 'w', encoding='utf-8') as fo:
    json.dump({'code_tgz_sha256': hashlib.sha256(fc.read()).hexdigest(), 'data_tgz_sha256': hashlib.sha256(fd.read()).hexdigest()}, fo)
if not os.path.exists(PY):
    sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
    reqs = ['numpy==1.26.4', 'pyyaml', 'torch==2.0.1+cu117', 'torchvision==0.15.2+cu117', 'opencv-python==4.6.0.66', 'decord==0.6.0', 'einops==0.4.1', 'hydra-core==1.2.0', 'omegaconf==2.3.0', 'tqdm', 'imageio',
            'scikit-image==0.19.3', 'psutil==5.9.8', 'pillow==10.3.0', 'accelerate==0.26.1', 'setuptools<81', 'scipy']
    with open('/content/req.txt', 'w', encoding='utf-8') as f:
        f.write('--extra-index-url https://download.pytorch.org/whl/cu117\n' + '\n'.join(reqs) + '\n')
    assert sh('uv pip install --python %s --index-strategy unsafe-best-match -r /content/req.txt' % PY) == 0
SRC = '/content/dinowm/acwm_phys_src'
COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'      # == 002 config.yaml code.commit
if not os.path.isdir(SRC + '/.git'):
    os.makedirs('/content/dinowm', exist_ok=True)
    sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
env = dict(os.environ, EXP017_DATA='/content/cloth_sim', EXP017_CACHE='/content/cache017', EXP002_CACHE='/content/cache002', ACWM_PHYS_SRC=SRC, WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1',
           DATASET_DIR='/content/dinowm/data', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV)
# mini 002-style cache (4 train rows, branch transform, frames only are used by `tracks`): built with the branch transform + decord
prep = r'''
import sys, json, numpy as np, torch, decord
sys.path.insert(0, "%s")
from datasets.img_transforms import default_transform
import os
tf = default_transform(img_size=224); d = "/content/cache002/q1_tokens"; os.makedirs(d, exist_ok=True)
rows = []; fr = np.zeros((4, 13, 224, 224, 3), np.uint8)
for i in range(4):
    name = "episode_%%05d.mp4" %% i
    v = decord.VideoReader("/content/cloth_sim/a060_train/" + name)
    x = torch.from_numpy(v.get_batch(list(range(0, 61, 5))).asnumpy()).permute(0, 3, 1, 2).float() / 255.0
    x = tf(x); fr[i] = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
    rows.append({"id": i, "part": "train", "level": "a060", "role": "trained", "split": "a060_train", "name": name, "nominal_log_area": float(np.log(0.599))})
np.save(d + "/frames_u8.npy", fr)
for n, sh in (("tokens_dino", (4, 13, 196, 384)), ("tokens_rand", (4, 13, 196, 384)), ("mask_feat", (4, 13, 3)), ("actions_raw", (4, 60, 6))):
    np.save(d + "/" + n + ".npy", np.zeros(sh, np.float16 if "tokens" in n else np.float32))
json.dump(rows, open(d + "/episodes.json", "w")); json.dump({"note": "SMOKE mini cache for tracks only; tokens/mask_feat/actions are zeros"}, open(d + "/meta.json", "w")); open(d + "/DONE", "w").write("ok")
''' % SRC
with open('/content/prep_cache.py', 'w', encoding='utf-8') as f:
    f.write(prep)
assert sh('%s /content/prep_cache.py' % PY, env) == 0
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
rc = sh('%s run.py tracks --max-episodes 4' % PY, env, EXP)              # (A)
if rc == 0:
    sh('%s run.py manifest' % PY, env, EXP)
    for v in ['M0', 'M1', 'M2', 'M3', 'M2-rand', 'M2-nosup', 'M3-remask']:   # (B)
        sh('%s run.py stage1 --variant %s --max-episodes 3 --max-steps 5' % (PY, v), env, EXP)
sh('tar -czf /content/out017.tgz -C %s results logs -C /content/cache017 tracks_smoke' % EXP)
