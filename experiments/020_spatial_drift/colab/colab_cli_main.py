"""Driver for the approved 020 MAIN extraction (6 models x 900 episodes). RUN 2026-11-24 (main extraction done, bundle sha256 c2d03c45...; see README.md). Same Colab session / venv / branch checkout as the smoke (colab_cli_smoke.py setup must have succeeded).
Drive is mounted at /content/drive and is READ ONLY here (nothing is ever written under /content/drive). The main run is refused unless config.yaml has pilot: false AND approved.gpu_main_extract: true
(a human flips both after the smoke; then rebuild the bundle with colab/make_code_bundle.sh <outdir> and upload it as /content/code020_main.tgz).
Order (each is one `colab exec -s exp020 --env STEP=<step> [--env RUN=<cond:seed>] -f colab/colab_cli_main.py`):
  code      extract /content/code020_main.tgz over /content/mylab (results/ and logs/ are not in the tarball and are kept); checks the flags
  data      copy the 002 cache (tokens_dino, frames_u8, mask_feat, actions_raw, episodes.json, meta.json, DONE) and the 6 runs' hydra.yaml, train_manifest.json, model_latest.pth to local disk (resumable)
  prep      run.py prep                       (cache assertions, coverage, readout parameters; main cache dir, separate from the smoke one)
  extract   RUN=single_ind:0 ... one model per call (a disconnect loses at most one model; finished models are skipped, partial files are removed)
  analyze   run.py analyze -> experiments/020_spatial_drift/results.json
  pack      derived results only -> /content/out020_main.tgz
Separate from the smoke: EXP002_CACHE=/content/cache002_full, EXP020_CACHE=/content/cache020_main, outputs in results/main (the smoke wrote results/smoke)."""
import json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', '')
RUN = os.environ.get('RUN', '')
R = '/content/mylab'; EXP = R + '/experiments/020_spatial_drift'; VENV = '/content/venv020'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'
DRIVE = '/content/drive/MyDrive/exp002_work'
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
CACHE_DST = '/content/cache002_full/q1_tokens'
CKPT_DST = '/content/dinowm/train_runs/outputs'
TIMING = '/content/timing_main.jsonl'
sys.path.insert(0, EXP + '/src')

ENV = dict(os.environ, DINO_WORK='/content/dinowm', EXP002_CACHE='/content/cache002_full', EXP020_CACHE='/content/cache020_main', DINO_TRAIN='/content/dinowm/train_runs', ACWM_PHYS_SRC=SRC,
           WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV)


def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()


def tlog(rec):
    rec['utc'] = time.strftime('%F %T', time.gmtime())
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


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), ENV, EXP)
    tlog({'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1)})
    return rc


if STEP == 'code':
    if not os.path.exists('/content/code020_main.tgz'):
        die('/content/code020_main.tgz not uploaded')
    if not os.path.isdir(R):
        die('smoke setup has not been done (%s missing)' % R)
    with tarfile.open('/content/code020_main.tgz') as tf:
        tf.extractall('/content')
    from exp020 import driver as D
    bad = D.flag_problems(load_cfg())
    if bad:
        die('; '.join(bad))
    print('code updated; flags ok', flush=True)
    sys.exit(0)

if STEP not in ('data', 'prep', 'extract', 'analyze', 'pack'):
    die('STEP must be one of code, data, prep, extract, analyze, pack')
from exp020 import driver as D
cfg = load_cfg()
if STEP != 'pack':
    bad = D.flag_problems(cfg)
    if bad:
        die('; '.join(bad))
if not os.path.isdir(DRIVE) and STEP == 'data':
    die('Drive is not mounted: %s' % DRIVE)

if STEP == 'data':
    files = [(CACHE_SRC, CACHE_DST, f) for f in D.CACHE_FILES]
    for rn in D.run_names(cfg):
        files += [(DRIVE + '/train_runs/outputs/' + rn, CKPT_DST + '/' + rn, f) for f in D.CKPT_FILES]
    miss = [s + '/' + f for s, d, f in files if not os.path.isfile(s + '/' + f)]
    if miss:
        die('required Drive files missing: %s' % miss)
    todo = [(s + '/' + f, d + '/' + f, os.path.getsize(s + '/' + f)) for s, d, f in files if D.needs_copy(s + '/' + f, d + '/' + f)]
    need = sum(t[2] for t in todo)
    free = shutil.disk_usage('/content').free
    print('to copy: %d files, %.2f GB; free %.2f GB' % (len(todo), need / 1e9, free / 1e9), flush=True)
    if not D.disk_ok(free, need + 1.0e9):          # +1 GB for outputs
        die('not enough free disk in /content: need %.2f GB x1.15, free %.2f GB' % ((need + 1e9) / 1e9, free / 1e9))
    if os.path.exists('/content/drive_copy_manifest_main.json'):
        with open('/content/drive_copy_manifest_main.json', encoding='utf-8') as f_man:
            man = json.load(f_man)
    else:
        man = {}
    for s, d, sz in todo:
        assert not os.path.abspath(d).startswith('/content/drive'), d
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = d + '.part'
        t0 = time.time()
        shutil.copyfile(s, tmp)
        if os.path.getsize(tmp) != sz:
            os.remove(tmp)
            die('size mismatch after copying %s' % s)
        os.replace(tmp, d)                           # a half-copied file never has the final name
        dt = time.time() - t0
        man[d] = {'bytes': sz, 'sha256': D.sha256(d), 'copy_seconds': round(dt, 2), 'MB_per_s': round(sz / 1e6 / max(dt, 1e-9), 2)}
        with open('/content/drive_copy_manifest_main.json', 'w', encoding='utf-8') as f_man:
            json.dump(man, f_man, indent=1)
        tlog({'stage': 'copy_from_drive', 'file': d, 'bytes': sz, 'seconds': round(dt, 2)})
    for s, d, f in files:                            # final size check of everything
        if D.needs_copy(s + '/' + f, d + '/' + f):
            die('final size check failed: %s' % (d + '/' + f))
    print('data ready', flush=True)
elif STEP == 'prep':
    sys.exit(0 if run('prep') == 0 else 1)
elif STEP == 'extract':
    runs = ['%s:%d' % (c, int(s)) for c in cfg['conditions'] for s in cfg['train_seeds']]
    if RUN not in runs:
        die('RUN must be one of %s' % runs)
    c, s = RUN.split(':')
    rn = 'exp002_%s_s%d' % (c, int(s))
    od = EXP + '/results/main/extract'
    npz, js = od + '/%s.npz' % rn, od + '/%s.json' % rn
    if D.extract_valid(npz, js):
        print('%s already extracted, skipped' % rn, flush=True)
        sys.exit(0)
    if D.clean_partial(npz, js):
        print('removed a partial extraction of %s' % rn, flush=True)
    sys.exit(0 if run('extract', '--runs', RUN) == 0 else 1)
elif STEP == 'analyze':
    od = EXP + '/results/main/extract'
    bad = [rn for rn in D.run_names(cfg) if not D.extract_valid('%s/%s.npz' % (od, rn), '%s/%s.json' % (od, rn))]
    if bad:
        die('extraction missing or partial for: %s' % bad)
    sys.exit(0 if run('analyze') == 0 else 1)
elif STEP == 'pack':
    # derived results only: results.json, results/ (attempts, main/extract npz+json, cost files), logs, timing, copy manifests (sizes + sha256 of what was read), prep meta + coverage. No tokens, frames or checkpoints.
    members = '-C %s results/main results/attempts.json logs results.json -C /content timing_main.jsonl drive_copy_manifest_main.json -C /content/cache020_main main/prep_meta.json main/cov.npy' % EXP
    for f in ('timing_cli.jsonl', 'tgz_sha.json', 'drive_copy_manifest.json'):
        if os.path.exists('/content/' + f):
            members += ' -C /content ' + f
    rc = sh('tar --exclude="*.pth" --exclude="tokens_dino.npy" --exclude="frames_u8.npy" -czf /content/out020_main.tgz ' + members)
    sh('ls -l /content/out020_main.tgz; du -sh %s/results/main' % EXP)
    sys.exit(rc)
