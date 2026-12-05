"""Driver for the 021 GPU SMOKE (2 items x 1 model). NOT RUN by the author (no colab command was issued). Drive is MOUNTED in the Colab VM (read only, /content/drive/MyDrive/exp002_work); only code021.tgz is uploaded.
Local:   bash experiments/021_c3_decompose/colab/make_code_bundle.sh      # -> ~/mylab_cache/exp021/code_bundle/code021.tgz (+ sha256.txt)
Colab (colab CLI), see README "명령 순서". Steps (STEP env): setup (venv, branch checkout, mini cache, checkpoint, check + selftest; writes /content/SETUP_OK or /content/SETUP_FAILED), smoke (prep, extract, analyze with --smoke), pack.
GIT_COMMIT (env string, required) = the git commit of the code that was bundled; it is recorded in /content/provenance.json and in the extraction/results files, together with the sha256 of /content/code021.tgz.
Nothing is ever written under /content/drive. smoke and pack refuse to run without SETUP_OK."""
import hashlib, json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', 'setup')
R = '/content/mylab'; EXP = R + '/experiments/021_c3_decompose'; VENV = '/content/venv021'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'; COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'
DRIVE = '/content/drive/MyDrive/exp002_work'                     # READ ONLY
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
RUNS = ['exp002_single_ind_s0']
CKPT_FILES = ['hydra.yaml', 'train_manifest.json', 'checkpoints/model_latest.pth']
OK, BAD = '/content/SETUP_OK', '/content/SETUP_FAILED'
TIMING = '/content/timing_smoke021.jsonl'
PROV = '/content/provenance.json'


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


def prov():
    if not os.path.exists(PROV):
        return {}
    with open(PROV, encoding='utf-8') as f:
        return json.load(f)


def env_for_run():
    p = prov()
    return dict(os.environ, DINO_WORK='/content/dinowm', EXP002_CACHE='/content/cache002', EXP021_CACHE='/content/cache021', DINO_TRAIN='/content/dinowm/train_runs', ACWM_PHYS_SRC=SRC,
                WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV,
                EXP021_GIT_COMMIT=p.get('git_commit', ''), EXP021_CODE_BUNDLE_SHA256=p.get('code021_sha256', ''))


def tlog(rec):
    rec['utc'] = time.strftime('%F %T', time.gmtime())
    with open(TIMING, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    print('>>>', rec, flush=True)


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), env_for_run(), EXP)
    tlog({'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1)})
    return rc


def fail(msg):
    print('SETUP FAILED:', msg, flush=True)
    with open(BAD, 'w', encoding='utf-8') as f:
        f.write(msg + '\n')
    if os.path.exists(OK):
        os.remove(OK)
    sys.exit(2)


def assert_not_drive(p):
    assert not os.path.abspath(p).startswith('/content/drive'), 'refusing to write under /content/drive: %s' % p


if STEP == 'setup':
    for f in (OK, BAD):
        if os.path.exists(f):
            os.remove(f)
    gc = os.environ.get('GIT_COMMIT', '').strip()
    if not gc:
        fail('GIT_COMMIT env string missing (pass --env GIT_COMMIT=<commit of the bundled code>)')
    if not os.path.isdir(DRIVE):
        fail('Drive is not mounted: %s does not exist (mount Drive in the Colab session first)' % DRIVE)
    need = [CACHE_SRC + '/' + f for f in ('tokens_dino.npy', 'frames_u8.npy', 'mask_feat.npy', 'actions_raw.npy', 'episodes.json', 'meta.json')]
    need += ['%s/train_runs/outputs/%s/%s' % (DRIVE, r, f) for r in RUNS for f in CKPT_FILES]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        fail('required Drive files missing: %s' % miss)
    if not os.path.exists('/content/code021.tgz'):
        fail('/content/code021.tgz not uploaded')
    if not os.path.isdir(R):
        with tarfile.open('/content/code021.tgz') as tf:
            tf.extractall('/content')
        src_root = [d for d in os.listdir('/content') if os.path.isdir('/content/%s/experiments/021_c3_decompose' % d)]
        if not src_root:
            fail('code tarball layout unexpected')
        if src_root[0] != 'mylab':
            os.rename('/content/' + src_root[0], R)
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': gc, 'code021_sha256': sha256('/content/code021.tgz'), 'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    print('provenance:', prov(), flush=True)
    if not os.path.exists(PY):
        sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
        if sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s/experiments/002_single_size_sweep/colab/requirements_colab.txt' % (PY, R)) != 0:
            fail('venv install failed')
    if not os.path.isdir(SRC + '/.git'):
        os.makedirs('/content/dinowm', exist_ok=True)
        sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; nproc; free -g | head -2')
    if run('mkmini_local', '--out', '/content/cache002', '--remote', CACHE_SRC) != 0:
        fail('mkmini_local failed')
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
            manifest['%s/%s' % (r, f)] = {'bytes': sz, 'sha256': sha256(d), 'copy_seconds': round(dt, 2)}
            tlog({'stage': 'copy_from_drive', 'file': '%s/%s' % (r, f), 'bytes': sz, 'seconds': round(dt, 2)})
    with open('/content/drive_copy_manifest_smoke021.json', 'w', encoding='utf-8') as f_man:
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
    for st, a in (('prep', ['--smoke']), ('extract', ['--smoke']), ('analyze', ['--smoke'])):
        if run(st, *a) != 0:
            print('STOPPED at stage', st, flush=True)
            sys.exit(1)
elif STEP == 'pack':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing')
    sh('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
    files = []
    for top in ('results', 'logs'):
        for dp, dn, fn in os.walk(EXP + '/' + top):
            files += [os.path.relpath(os.path.join(dp, f), EXP) for f in fn]
    files += [f for f in ('results_smoke.json',) if os.path.exists(EXP + '/' + f)]
    man = {f: {'bytes': os.path.getsize(EXP + '/' + f), 'sha256': sha256(EXP + '/' + f)} for f in sorted(files)}
    man['_provenance'] = prov()
    with open('/content/pack_manifest_smoke021.json', 'w', encoding='utf-8') as f_pk:
        json.dump(man, f_pk, indent=1)
    sh('tar -czf /content/out021_smoke.tgz -C %s results logs results_smoke.json -C /content timing_smoke021.jsonl provenance.json drive_copy_manifest_smoke021.json pack_manifest_smoke021.json -C /content/cache021 smoke/prep_meta.json' % EXP)
    print('PACK_SHA256', sha256('/content/out021_smoke.tgz'), flush=True)
    sh('ls -l /content/out021_smoke.tgz')
else:
    print('STEP must be setup, smoke or pack')
    sys.exit(2)
