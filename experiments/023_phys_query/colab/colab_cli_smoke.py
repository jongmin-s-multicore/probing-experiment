"""Driver for the 023 GPU SMOKE on a Colab CLI session (design doc 5.2: small caches, 3 arms x 50 steps, 3 test episodes/level; reads time, VRAM, errors only).  NOT RUN until a human has
approved the smoke run AND set approved.gpu_smoke: true in config.yaml before bundling (this driver never edits the config; run.py refuses otherwise).
  bash make_code_bundle.sh ; python make_smoke_data.py --ckpt-root <...> --out smoke_inputs023.tar
  colab new -s exp023 --gpu L4
  colab upload -s exp023 code023.tgz /content/code023.tgz ; colab upload -s exp023 smoke_inputs023.tar /content/smoke_inputs023.tar    (40 MB parts: /content/smoke_inputs023.tar.part*)
  colab exec -s exp023 --timeout 3000 --env STEP=setup --env GIT_COMMIT=<commit> -f colab_cli_smoke.py
  colab exec -s exp023 --timeout 7200 --env STEP=smoke -f colab_cli_smoke.py
  colab exec -s exp023 --timeout 600  --env STEP=pack  -f colab_cli_smoke.py ; colab download -s exp023 /content/out023_smoke.tgz ; colab stop -s exp023
Nothing is written under /content/drive. Each stage is attempted at most 3 times by run.py (results/attempts.json)."""
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', 'setup')
R = '/content/mylab'; EXP = R + '/experiments/023_phys_query'; VENV = '/content/venv023'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'; COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'
OK, BAD = '/content/SETUP_OK', '/content/SETUP_FAILED'
TIMING, PROV = '/content/timing_smoke023.jsonl', '/content/provenance023.json'
ENV = dict(os.environ, DINO_WORK='/content/dinowm', DATASET_DIR='/content/dinowm/data', EXP023_DATA='/content/cloth_sim', EXP023_TRAIN='/content/dinowm/train_runs_023',
           DINO_TRAIN='/content/dinowm/train_runs', EXP023_CACHE='/content/cache023', ACWM_PHYS_SRC=SRC, WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1',
           MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV)


def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def tlog(rec):
    rec['utc'] = time.strftime('%F %T', time.gmtime())
    with open(TIMING, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    print('>>>', rec, flush=True)


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), ENV, EXP)
    tlog({'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1)})
    return rc


def fail(msg):
    print('SETUP FAILED:', msg, flush=True)
    with open(BAD, 'w', encoding='utf-8') as f:
        f.write(msg + '\n')
    if os.path.exists(OK):
        os.remove(OK)
    sys.exit(2)


if STEP == 'setup':
    for f in (OK, BAD):
        if os.path.exists(f):
            os.remove(f)
    t_setup = time.time()
    gc = os.environ.get('GIT_COMMIT', '').strip()
    if not gc:
        fail('GIT_COMMIT env string missing')
    parts = sorted(glob.glob('/content/smoke_inputs023.tar.part*'))
    if parts and not os.path.exists('/content/smoke_inputs023.tar'):
        with open('/content/smoke_inputs023.tar', 'wb') as fo:
            for pth in parts:
                with open(pth, 'rb') as fi:
                    shutil.copyfileobj(fi, fo)
    for f in ('/content/code023.tgz', '/content/smoke_inputs023.tar'):
        if not os.path.exists(f):
            fail('%s not uploaded' % f)
    if not os.path.isdir(R):
        with tarfile.open('/content/code023.tgz') as tf:
            tf.extractall('/content')
        d = [x for x in os.listdir('/content') if os.path.isdir('/content/%s/experiments/023_phys_query' % x)]
        if not d:
            fail('code tarball layout unexpected')
        if d[0] != 'mylab':
            os.rename('/content/' + d[0], R)
    import yaml
    with open(EXP + '/config.yaml', encoding='utf-8') as f_cfg:
        cfg = yaml.safe_load(f_cfg)
    if cfg['approved']['gpu_smoke'] is not True:
        fail('config.yaml approved.gpu_smoke is not true: a human must approve the smoke run and set it before bundling (run.py would refuse)')
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': gc, 'code023_sha256': sha256('/content/code023.tgz'), 'smoke_inputs_sha256': sha256('/content/smoke_inputs023.tar'), 'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    t0 = time.time()
    if not os.path.exists(PY):
        sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
        if sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s/experiments/002_single_size_sweep/colab/requirements_colab.txt' % (PY, R)) != 0:
            fail('venv install failed')
    tlog({'stage': 'venv', 'seconds': round(time.time() - t0, 1)})
    if not os.path.isdir(SRC + '/.git'):
        os.makedirs('/content/dinowm', exist_ok=True)
        sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
    with tarfile.open('/content/smoke_inputs023.tar') as tf:
        tf.extractall('/content')
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; nproc; free -g | head -2')
    sh('%s -c "import torch,hydra,decord,cv2,einops;print(torch.__version__,torch.cuda.is_available(),cv2.__version__)"' % PY)
    bad = [st for st in ('check', 'selftest') if run(st) != 0]
    if bad:
        fail('stage(s) failed in setup: %s' % bad)
    tlog({'stage': 'setup_total', 'seconds': round(time.time() - t_setup, 1)})
    with open(OK, 'w', encoding='utf-8') as f_ok:
        f_ok.write('ok\n')
    print('SETUP OK', flush=True)
elif STEP == 'smoke':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing (see %s)' % BAD)
    seq = [('manifest',), ('cache', '--kind', 'train', '--smoke', '--seed', '0'), ('cache', '--kind', 'eval', '--smoke', '--seed', '0')]
    for arm in ('N-ft', 'Q', 'Q-obj'):
        seq.append(('train', '--arm', arm, '--seed', '0', '--smoke'))
        seq.append(('evaluate', '--arm', arm, '--seed', '0', '--smoke'))
    seq.append(('aggregate', '--smoke'))
    for st in seq:
        sh('nvidia-smi --query-gpu=memory.used --format=csv,noheader')
        if run(*st) != 0:
            print('STOPPED at', st, flush=True)
            sys.exit(1)
elif STEP == 'pack':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing')
    sh('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
    sh('tar -czf /content/out023_smoke.tgz -C %s logs results results_smoke.json -C /content timing_smoke023.jsonl provenance023.json' % EXP)
    print('PACK_SHA256', sha256('/content/out023_smoke.tgz'), flush=True)
else:
    print('STEP must be setup, smoke or pack')
    sys.exit(2)
