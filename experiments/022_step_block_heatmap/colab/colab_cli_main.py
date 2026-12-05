"""Driver for the 022 MAIN extraction (6 models, one model per call). NOT RUN by the author. Same Colab session / venv / thread0 checkout as the smoke (colab_cli_smoke.py setup must have succeeded: /content/SETUP_OK).
Refused unless config.yaml has pilot: false AND approved.gpu_main: true (the human sets these after reading the smoke cost report, then rebuilds the bundle with colab/make_code_bundle.sh and uploads it as /content/code022.tgz).
Steps (STEP env): code (extract the new bundle, flag check, provenance), data (copy the 002 cache and the 6 runs' hydra.yaml, train_manifest.json, model_latest.pth to local disk; resumable, size-checked),
pool, extract (RUN=<cond>:<seed>), analyze (optional here: the CPU analysis can also run locally on the downloaded pooled.npy files), pack (tar of results/main without the large pooled.npy unless PACK_POOLED=1).
COMPUTE CAP: the user's cap is 3 CU. The driver cannot read CU; it prints cumulative logged seconds at every step. Check the balance by hand."""
import hashlib, json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', '')
RUN = os.environ.get('RUN', '')
R = '/content/mylab'; EXP = R + '/experiments/022_step_block_heatmap'; VENV = '/content/venv022'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'
DRIVE = '/content/drive/MyDrive/exp002_work'
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
CACHE_DST = '/content/cache002_full/q1_tokens'
CKPT_DST = '/content/dinowm/train_runs/outputs'
TIMING = '/content/timing_main022.jsonl'
PROV = '/content/provenance.json'
OK = '/content/SETUP_OK'
OUTDIR = '/content/out022'
CACHE_FILES = ['tokens_dino.npy', 'frames_u8.npy', 'actions_raw.npy', 'episodes.json', 'meta.json', 'DONE']
CKPT_FILES = ['hydra.yaml', 'train_manifest.json', 'checkpoints/model_latest.pth']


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
    return dict(os.environ, EXP022_DATA=CACHE_DST, EXP022_TRAIN=CKPT_DST, EXP022_OUT=OUTDIR, ACWM_PHYS_SRC=SRC, WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1',
                MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV, EXP022_GIT_COMMIT=p.get('git_commit', ''), EXP022_CODE_BUNDLE_SHA256=p.get('code022_sha256', ''))


def cum_seconds():
    if not os.path.exists(TIMING):
        return 0.0
    with open(TIMING, encoding='utf-8') as f:
        return sum(json.loads(l).get('seconds', 0.0) for l in f if l.strip())


def tlog(rec):
    rec['utc'] = time.strftime('%F %T', time.gmtime())
    rec['cumulative_logged_seconds'] = round(cum_seconds() + rec.get('seconds', 0.0), 1)
    with open(TIMING, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    print('>>>', rec, flush=True)


def die(msg, code=2):
    print('REFUSED/FAILED:', msg, flush=True)
    sys.exit(code)


def load_cfg():
    import yaml
    with open(EXP + '/config.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def flag_problems(cfg):
    bad = []
    if cfg.get('pilot') is not False:
        bad.append('config pilot is %r, the main run needs pilot: false' % (cfg.get('pilot'),))
    ap = cfg.get('approved', {})
    if ap.get('gpu_main') is not True:
        bad.append('config approved.gpu_main is %r, the main run needs true' % (ap.get('gpu_main'),))
    return bad


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), env_for_run(), EXP)
    tlog({'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1)})
    return rc


if STEP not in ('code', 'data', 'pool', 'extract', 'analyze', 'pack'):
    die('STEP must be one of code, data, pool, extract, analyze, pack')
if not os.path.exists(OK):
    die('SETUP_OK marker missing: colab_cli_smoke.py setup did not finish successfully')
print('cumulative logged seconds so far: %.1f (cap: 3 CU, check the CU balance by hand)' % cum_seconds(), flush=True)

if STEP == 'code':
    gc = os.environ.get('GIT_COMMIT', '').strip()
    if not gc:
        die('GIT_COMMIT env string missing')
    if not os.path.exists('/content/code022.tgz'):
        die('/content/code022.tgz not uploaded')
    with tarfile.open('/content/code022.tgz') as tf:
        tf.extractall('/content')
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': gc, 'code022_sha256': sha256('/content/code022.tgz'), 'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    bad = flag_problems(load_cfg())
    if bad:
        die('; '.join(bad))
    print('code updated; flags ok; provenance', prov(), flush=True)
    sys.exit(0)

cfg = load_cfg()
bad = flag_problems(cfg)
if bad and STEP != 'pack':
    die('; '.join(bad))
if STEP != 'pack' and (not prov().get('git_commit') or not prov().get('code022_sha256')):
    die('provenance missing: run STEP=code with GIT_COMMIT first')

RUNS = ['%s:%d' % (c, int(s)) for c in cfg['conditions'] for s in cfg['train_seeds']]
RNAMES = ['exp002_%s_s%d' % (c, int(s)) for c in cfg['conditions'] for s in cfg['train_seeds']]

if STEP == 'data':
    if not os.path.isdir(DRIVE):
        die('Drive is not mounted: %s' % DRIVE)
    files = [(CACHE_SRC, CACHE_DST, f) for f in CACHE_FILES]
    for rn in RNAMES:
        files += [(DRIVE + '/train_runs/outputs/' + rn, CKPT_DST + '/' + rn, f) for f in CKPT_FILES]
    miss = [s + '/' + f for s, d, f in files if not os.path.isfile(s + '/' + f)]
    if miss:
        die('required Drive files missing: %s' % miss)
    todo = [(s + '/' + f, d + '/' + f, os.path.getsize(s + '/' + f)) for s, d, f in files if (not os.path.isfile(d + '/' + f)) or os.path.getsize(d + '/' + f) != os.path.getsize(s + '/' + f)]
    need = sum(t[2] for t in todo)
    free = shutil.disk_usage('/content').free
    print('to copy: %d files, %.2f GB; free %.2f GB' % (len(todo), need / 1e9, free / 1e9), flush=True)
    if free < (need + 6.0e9 + 6 * 0.9e9) * 1.15:
        die('not enough free disk in /content (need copy + 6 pooled.npy outputs): free %.2f GB' % (free / 1e9))
    for s, d, sz in todo:
        assert not os.path.abspath(d).startswith('/content/drive'), d
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = d + '.part'
        t0 = time.time()
        shutil.copyfile(s, tmp)
        if os.path.getsize(tmp) != sz:
            os.remove(tmp)
            die('size mismatch after copying %s' % s)
        os.replace(tmp, d)
        dt = time.time() - t0
        tlog({'stage': 'copy_from_drive', 'file': d, 'bytes': sz, 'seconds': round(dt, 2), 'MB_per_s': round(sz / 1e6 / max(dt, 1e-9), 2)})
    print('data ready', flush=True)
elif STEP == 'pool':
    sys.exit(0 if run('pool') == 0 else 1)
elif STEP == 'extract':
    if RUN not in RUNS:
        die('RUN must be one of %s' % RUNS)
    sys.exit(0 if run('extract', '--runs', RUN) == 0 else 1)
elif STEP == 'analyze':
    sys.exit(0 if run('analyze') == 0 else 1)
elif STEP == 'pack':
    excl = '' if os.environ.get('PACK_POOLED') == '1' else '--exclude=pooled.npy '
    sh('tar %s-czf /content/out022_main.tgz -C %s main attempts.json -C %s logs results.json -C /content timing_main022.jsonl provenance.json' % (excl, OUTDIR, EXP))
    print('PACK_SHA256', sha256('/content/out022_main.tgz'), flush=True)
    sh('ls -l /content/out022_main.tgz; du -sh %s/main' % OUTDIR)
else:
    die('unknown step')
