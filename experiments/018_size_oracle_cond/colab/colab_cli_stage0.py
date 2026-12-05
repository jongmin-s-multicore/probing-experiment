"""Driver for the 0-stage on a Colab CLI session (no git push, no Drive mount: code/data/checkpoints are uploaded as tarballs).  NOT RUN until a session exists.
  colab new -s exp018 --gpu L4
  colab upload -s exp018 code018.tgz /content/code018.tgz ; colab upload -s exp018 data018.tgz /content/data018.tgz
  colab upload -s exp018 ckpt002.tgz /content/ckpt002.tgz            # exp002_multi_60_ind_160_s{0,1,2}/{hydra.yaml,train_manifest.json,checkpoints/model_latest.pth}
  colab exec -s exp018 --timeout 3000  --env STEP=setup  -f colab_cli_stage0.py
  colab exec -s exp018 --timeout 7200  --env STEP=smoke  -f colab_cli_stage0.py
  colab exec -s exp018 --timeout 7200  --env STEP=g      -f colab_cli_stage0.py
  colab exec -s exp018 --timeout 600   --env STEP=pack   -f colab_cli_stage0.py ; colab download -s exp018 /content/out018.tgz ; colab stop -s exp018"""
import hashlib, json, os, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', 'setup')
R = '/content/mylab018'; EXP = R + '/experiments/018_size_oracle_cond'; VENV = '/content/venv018'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'; COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'


def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()


ENV = dict(os.environ, DINO_WORK='/content/dinowm', DATASET_DIR='/content/dinowm/data', EXP018_DATA='/content/cloth_sim', EXP018_TRAIN='/content/dinowm/train_runs_018',
           DINO_TRAIN='/content/dinowm/train_runs', EXP018_CACHE='/content/cache018', ACWM_PHYS_SRC=SRC, WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
           PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV)


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), ENV, EXP)
    rec = {'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1), 'utc': time.strftime('%F %T', time.gmtime())}
    with open('/content/timing_cli.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    print('>>>', rec, flush=True)
    assert rc == 0, 'stage failed: %s' % rec
    return rec


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


if STEP == 'setup':
    for base in ('data018', 'ckpt002'):          # the Colab upload API rejected single files above about 100 MB (HTTP 500): parts of 40 MB are joined here
        parts = sorted(f for f in os.listdir('/content') if f.startswith(base + '.part.'))
        if parts and not os.path.exists('/content/%s.tgz' % base):
            sh('cat %s > /content/%s.tgz' % (' '.join('/content/' + f for f in parts), base))
    if not os.path.isdir(R):
        with tarfile.open('/content/code018.tgz') as tf:
            tf.extractall('/content')
        with tarfile.open('/content/data018.tgz') as tf:
            tf.extractall('/content')
        if os.path.exists('/content/ckpt002.tgz'):
            os.makedirs('/content/dinowm/train_runs/outputs', exist_ok=True)
            with tarfile.open('/content/ckpt002.tgz') as tf:
                tf.extractall('/content/dinowm/train_runs/outputs')
    with open('/content/tgz_sha.json', 'w', encoding='utf-8') as f:
        json.dump({k: _sha256_file('/content/%s.tgz' % k) for k in ('code018', 'data018', 'ckpt002') if os.path.exists('/content/%s.tgz' % k)}, f)
    if not os.path.exists(PY):
        sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
        assert sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s/experiments/002_single_size_sweep/colab/requirements_colab.txt' % (PY, R)) == 0
    if not os.path.isdir(SRC + '/.git'):
        os.makedirs('/content/dinowm', exist_ok=True)
        sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
    patch = R + '/experiments/002_single_size_sweep/colab/train_resume.patch'
    if sh('git -C %s apply --reverse --check %s' % (SRC, patch)) != 0:
        assert sh('git -C %s apply %s' % (SRC, patch)) == 0
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; nproc; free -g | head -2')
    sh('%s -c "import torch,hydra,decord,pkg_resources,wandb;print(torch.__version__,torch.cuda.is_available())"' % PY)
    run('check'); run('manifest'); run('selftest')
elif STEP == 'smoke':
    for arm in ('N', 'O'):
        run('train', '--arm', arm, '--seed', '0', '--smoke')
    run('cache', '--smoke', '--from-run', 'exp018smoke_N_s0')
    for arm in ('N', 'O'):
        run('evaluate', '--arm', arm, '--seed', '0', '--smoke')
    run('smoke_checks', '--smoke')
elif STEP == 'g':
    run('cache', '--from-run', '/content/dinowm/train_runs/outputs/exp002_multi_60_ind_160_s0')
    run('stage0_g')
elif STEP == 'pack':
    sh('tar -czf /content/out018.tgz --exclude=checkpoints --exclude="*.png" --exclude=rollout_plots -C %s results logs manifests -C /content timing_cli.jsonl tgz_sha.json -C /content/dinowm/train_runs_018 outputs' % EXP)
