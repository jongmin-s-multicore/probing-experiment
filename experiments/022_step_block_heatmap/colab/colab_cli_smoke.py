"""Driver for the 022 GPU SMOKE (1 model: single_ind s0, mini cache: 2 test episodes per level + 20 probe-training rows per level). Drive is MOUNTED in the Colab VM (read only,
/content/drive/MyDrive/exp002_work); only code022.tgz is uploaded. Steps (STEP env): setup (venv, thread0 checkout, mini cache, checkpoint, check + selftest; writes /content/SETUP_OK or /content/SETUP_FAILED),
smoke (pool, extract, analyze with --smoke), pack. GIT_COMMIT (env string, required in setup) is recorded in /content/provenance.json with the sha256 of /content/code022.tgz.
Nothing is ever written under /content/drive. Each stage is attempted at most 3 times by run.py (results/attempts.json)."""
import hashlib, json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', 'setup')
R = '/content/mylab'; EXP = R + '/experiments/022_step_block_heatmap'; VENV = '/content/venv022'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'; COMMIT = '5a640bed66002eca7bdb31d10b2bde59ad944551'
DRIVE = '/content/drive/MyDrive/exp002_work'                     # READ ONLY
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
MINI = '/content/cache022_smoke'
RUNS = ['exp002_single_ind_s0']
CKPT_FILES = ['hydra.yaml', 'train_manifest.json', 'checkpoints/model_latest.pth']
OK, BAD = '/content/SETUP_OK', '/content/SETUP_FAILED'
TIMING = '/content/timing_smoke022.jsonl'
PROV = '/content/provenance.json'
OUTDIR = '/content/out022'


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
    return dict(os.environ, EXP022_DATA=MINI, EXP022_TRAIN='/content/dinowm/train_runs/outputs', EXP022_OUT=OUTDIR, ACWM_PHYS_SRC=SRC,
                WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV,
                EXP022_GIT_COMMIT=p.get('git_commit', ''), EXP022_CODE_BUNDLE_SHA256=p.get('code022_sha256', ''))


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
    t_setup = time.time()
    gc = os.environ.get('GIT_COMMIT', '').strip()
    if not gc:
        fail('GIT_COMMIT env string missing (pass --env GIT_COMMIT=<commit of the bundled code>)')
    import glob
    parts = sorted(glob.glob('/content/smoke_inputs.tar.part*'))     # the Jupyter upload API refuses one 670 MB file: uploaded in 40 MB parts
    if parts and not os.path.exists('/content/smoke_inputs.tar'):
        with open('/content/smoke_inputs.tar', 'wb') as fo:
            for pth in parts:
                with open(pth, 'rb') as fi:
                    shutil.copyfileobj(fi, fo)
        print('reassembled smoke_inputs.tar from %d parts, sha256 %s' % (len(parts), sha256('/content/smoke_inputs.tar')), flush=True)
    UPLOADED = os.path.exists('/content/smoke_inputs.tar')           # no-Drive mode: mini cache + checkpoint files were read locally (rclone, read only) and uploaded
    if not UPLOADED:
        if not os.path.isdir(DRIVE):
            fail('Drive is not mounted: %s does not exist (mount Drive in the Colab session first, or upload /content/smoke_inputs.tar)' % DRIVE)
        need = [CACHE_SRC + '/' + f for f in ('tokens_dino.npy', 'frames_u8.npy', 'actions_raw.npy', 'episodes.json', 'meta.json')]
        need += ['%s/train_runs/outputs/%s/%s' % (DRIVE, r, f) for r in RUNS for f in CKPT_FILES]
        miss = [p for p in need if not os.path.isfile(p)]
        if miss:
            fail('required Drive files missing: %s' % miss)
    if not os.path.exists('/content/code022.tgz'):
        fail('/content/code022.tgz not uploaded')
    if not os.path.isdir(R):
        with tarfile.open('/content/code022.tgz') as tf:
            tf.extractall('/content')
        src_root = [d for d in os.listdir('/content') if os.path.isdir('/content/%s/experiments/022_step_block_heatmap' % d)]
        if not src_root:
            fail('code tarball layout unexpected')
        if src_root[0] != 'mylab':
            os.rename('/content/' + src_root[0], R)
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': gc, 'code022_sha256': sha256('/content/code022.tgz'), 'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    print('provenance:', prov(), flush=True)
    t0 = time.time()
    if not os.path.exists(PY):
        sh('pip install -q uv && uv venv --python 3.9 %s' % VENV)
        if sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s/experiments/002_single_size_sweep/colab/requirements_colab.txt' % (PY, R)) != 0:
            fail('venv install failed')
        if sh('uv pip install --python %s matplotlib' % PY) != 0:
            fail('matplotlib install failed (selftest builds figures)')
    tlog({'stage': 'venv', 'seconds': round(time.time() - t0, 1)})
    t0 = time.time()
    if not os.path.isdir(SRC + '/.git'):
        os.makedirs('/content/dinowm', exist_ok=True)
        sh('git clone --no-checkout https://github.com/jongmin-s-multicore/thread0.git %s && git -C %s checkout --detach %s' % (SRC, SRC, COMMIT))
    tlog({'stage': 'git_checkout', 'seconds': round(time.time() - t0, 1)})
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; nproc; free -g | head -2')
    manifest = {}
    if UPLOADED:
        t0 = time.time()
        with tarfile.open('/content/smoke_inputs.tar') as tf:
            tf.extractall('/content')
        tlog({'stage': 'extract_uploaded_inputs', 'seconds': round(time.time() - t0, 1)})
        manifest['smoke_inputs.tar'] = {'bytes': os.path.getsize('/content/smoke_inputs.tar'), 'sha256': sha256('/content/smoke_inputs.tar')}
        for r in RUNS:
            for f in CKPT_FILES:
                manifest['%s/%s' % (r, f)] = {'bytes': os.path.getsize('/content/dinowm/train_runs/outputs/%s/%s' % (r, f))}
    elif run('mkmini', '--out', MINI, '--remote', CACHE_SRC) != 0:
        fail('mkmini failed')
    for r in ([] if UPLOADED else RUNS):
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
    with open('/content/drive_copy_manifest_smoke022.json', 'w', encoding='utf-8') as f_man:
        json.dump(manifest, f_man, indent=1)
    sh('%s -c "import torch,hydra,cv2;print(torch.__version__,torch.cuda.is_available(),cv2.__version__)"' % PY)
    bad = [st for st in ('check', 'selftest') if run(st) != 0]
    if bad:
        fail('stage(s) failed in setup: %s (see logs in %s/logs)' % (bad, EXP))
    tlog({'stage': 'setup_total', 'seconds': round(time.time() - t_setup, 1)})
    with open(OK, 'w', encoding='utf-8') as f_ok:
        f_ok.write('ok\n')
    print('SETUP OK', flush=True)
elif STEP == 'smoke':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing: setup did not finish successfully (see %s)' % BAD)
    for st in ('pool', 'extract', 'analyze'):
        rc = run(st, '--smoke')
        if rc != 0:
            print('STOPPED at stage', st, 'rc', rc, flush=True)
            sys.exit(1)
elif STEP == 'pack':
    if not os.path.exists(OK):
        fail('SETUP_OK marker missing')
    sh('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
    files = []
    for base, tops in ((EXP, ('logs',)), (OUTDIR, ('smoke',))):
        for top in tops:
            for dp, dn, fn in os.walk(base + '/' + top):
                files += [(base, os.path.relpath(os.path.join(dp, f), base)) for f in fn]
    files += [(OUTDIR, 'attempts.json')] if os.path.exists(OUTDIR + '/attempts.json') else []
    files += [(EXP, 'results_smoke.json')] if os.path.exists(EXP + '/results_smoke.json') else []
    man = {('%s/%s' % ('out022' if b == OUTDIR else 'exp', f)): {'bytes': os.path.getsize(b + '/' + f), 'sha256': sha256(b + '/' + f)} for b, f in sorted(files)}
    man['_provenance'] = prov()
    with open('/content/pack_manifest_smoke022.json', 'w', encoding='utf-8') as f_pk:
        json.dump(man, f_pk, indent=1)
    sh('tar -czf /content/out022_smoke.tgz -C %s smoke attempts.json -C %s logs results_smoke.json -C /content timing_smoke022.jsonl provenance.json drive_copy_manifest_smoke022.json pack_manifest_smoke022.json' % (OUTDIR, EXP))
    print('PACK_SHA256', sha256('/content/out022_smoke.tgz'), flush=True)
    sh('ls -l /content/out022_smoke.tgz; du -sh %s/smoke; ls -l %s/smoke/extract/*/' % (OUTDIR, OUTDIR))
else:
    print('STEP must be setup, smoke or pack')
    sys.exit(2)
