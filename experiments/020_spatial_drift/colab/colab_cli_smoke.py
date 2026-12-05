"""Driver for the approved 020 GPU smoke (hypotheses.md 후보 P: Colab L4, 4 episodes only). NOT RUN. Data come from Google Drive MOUNTED in the Colab VM (read only); only code020.tgz is uploaded.
Local:   bash colab/make_code_bundle.sh                        # -> ~/mylab_cache/exp020/code_bundle/code020.tgz
Colab (colab CLI):
  colab new -s exp020 --gpu L4
  (mount Drive in the session so that /content/drive/MyDrive/exp002_work exists; the mount itself is interactive and is NOT done by this script)
  colab upload -s exp020 ~/mylab_cache/exp020/code_bundle/code020.tgz /content/code020.tgz
  colab exec -s exp020 --timeout 3000 --env STEP=setup -f colab/colab_cli_smoke.py
  colab exec -s exp020 --timeout 7200 --env STEP=smoke -f colab/colab_cli_smoke.py
  colab exec -s exp020 --timeout 600  --env STEP=pack  -f colab/colab_cli_smoke.py ; colab download -s exp020 /content/out020.tgz ; colab stop -s exp020
Nothing is ever written under /content/drive. setup writes /content/SETUP_OK on success or /content/SETUP_FAILED (with the reason) and exits non-zero; smoke refuses to run without SETUP_OK."""
import hashlib, json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', 'setup')
R = '/content/mylab'; EXP = R + '/experiments/020_spatial_drift'; VENV = '/content/venv020'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'; COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'
DRIVE = '/content/drive/MyDrive/exp002_work'                     # READ ONLY
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
RUNS = ['exp002_single_ind_s0', 'exp002_multi_60_ind_160_s0']
CKPT_FILES = ['hydra.yaml', 'train_manifest.json', 'checkpoints/model_latest.pth']
OK, BAD = '/content/SETUP_OK', '/content/SETUP_FAILED'


def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()


ENV = dict(os.environ, DINO_WORK='/content/dinowm', EXP002_CACHE='/content/cache002', EXP020_CACHE='/content/cache020', DINO_TRAIN='/content/dinowm/train_runs', ACWM_PHYS_SRC=SRC,
           WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV)


def tlog(rec):
    rec['utc'] = time.strftime('%F %T', time.gmtime())
    with open('/content/timing_cli.jsonl', 'a', encoding='utf-8') as f:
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def assert_not_drive(p):
    assert not os.path.abspath(p).startswith('/content/drive'), 'refusing to write under /content/drive: %s' % p


if STEP == 'setup':
    for f in (OK, BAD):
        if os.path.exists(f):
            os.remove(f)
    if not os.path.isdir(DRIVE):
        fail('Drive is not mounted: %s does not exist (mount Drive in the Colab session first)' % DRIVE)
    need = [CACHE_SRC + '/' + f for f in ('tokens_dino.npy', 'frames_u8.npy', 'mask_feat.npy', 'actions_raw.npy', 'episodes.json', 'meta.json')]
    need += ['%s/train_runs/outputs/%s/%s' % (DRIVE, r, f) for r in RUNS for f in CKPT_FILES]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        fail('required Drive files missing: %s' % miss)
    if not os.path.exists('/content/code020.tgz'):
        fail('/content/code020.tgz not uploaded')
    if not os.path.isdir(R):
        with tarfile.open('/content/code020.tgz') as tf:
            tf.extractall('/content')
        src_root = [d for d in os.listdir('/content') if os.path.isdir('/content/%s/experiments/020_spatial_drift' % d)]
        if not src_root:
            fail('code tarball layout unexpected')
        if src_root[0] != 'mylab':
            os.rename('/content/' + src_root[0], R)
    with open('/content/tgz_sha.json', 'w', encoding='utf-8') as f:
        json.dump({'code020': sha256('/content/code020.tgz')}, f)
    if not os.path.exists(PY):
        sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
        if sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s/experiments/002_single_size_sweep/colab/requirements_colab.txt' % (PY, R)) != 0:
            fail('venv install failed')
    if not os.path.isdir(SRC + '/.git'):
        os.makedirs('/content/dinowm', exist_ok=True)
        sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; nproc; free -g | head -2')
    # mini cache from the mounted files (reads only the 52 selected episodes, in coalesced runs; the 3.5 GB files are not copied)
    if run('mkmini_local', '--out', '/content/cache002', '--remote', CACHE_SRC) != 0:
        fail('mkmini_local failed')
    # checkpoints: only the three files per run, copied (timed) to local disk
    manifest = {}
    for r in RUNS:
        for f in CKPT_FILES:
            s = '%s/train_runs/outputs/%s/%s' % (DRIVE, r, f)
            d = '/content/dinowm/train_runs/outputs/%s/%s' % (r, f)
            assert_not_drive(d)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            t0 = time.time()
            shutil.copyfile(s, d)
            dt = time.time() - t0
            sz = os.path.getsize(d)
            if sz != os.path.getsize(s):
                fail('size mismatch after copy: %s' % s)
            manifest['%s/%s' % (r, f)] = {'bytes': sz, 'sha256': sha256(d), 'copy_seconds': round(dt, 2), 'MB_per_s': round(sz / 1e6 / max(dt, 1e-9), 2)}
            tlog({'stage': 'copy_from_drive', 'file': '%s/%s' % (r, f), 'bytes': sz, 'seconds': round(dt, 2)})
    with open('/content/drive_copy_manifest.json', 'w', encoding='utf-8') as f_man:
        json.dump(manifest, f_man, indent=1)
    sh('%s -c "import torch,hydra,cv2;print(torch.__version__,torch.cuda.is_available(),cv2.__version__)"' % PY)
    bad = [st for st in ('check', 'selftest') if run(st) != 0]
    if bad:
        fail('stage(s) failed in setup: %s (see logs in %s/logs)' % (bad, EXP))
    with open(OK, 'w', encoding='utf-8') as f_ok:
        f_ok.write('ok\n')
    print('SETUP OK', flush=True)
elif STEP == 'smoke':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing: setup did not finish successfully (see %s)' % BAD)
    for st, a in (('prep', ['--smoke']), ('extract', ['--smoke']), ('analyze', ['--smoke']), ('smoke_report', ['--smoke'])):
        if run(st, *a) != 0:
            print('STOPPED at stage', st, flush=True)
            sys.exit(1)
elif STEP == 'pack':
    sh('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
    # derived results only: nothing from /content/drive, no checkpoints, no token/frame caches
    sh('tar -czf /content/out020.tgz -C %s results logs results_smoke.json -C /content timing_cli.jsonl tgz_sha.json drive_copy_manifest.json -C /content/cache020 smoke/prep_meta.json' % EXP)
