"""Driver for the 021 MAIN extraction (6 models; one model per call). NOT RUN by the author. Same Colab session / venv / branch checkout as the smoke (colab_cli_smoke.py setup must have succeeded: /content/SETUP_OK).
Drive is mounted read only at /content/drive. The main run is refused unless config.yaml has pilot: false AND approved.hypothesis: true AND approved.gpu: true AND c3_tol unchanged (the human sets these, then rebuilds the bundle
with colab/make_code_bundle.sh and uploads it as /content/code021.tgz). GIT_COMMIT (env string) is required in the `code` step and is recorded in /content/provenance.json together with the sha256 of the uploaded bundle.
Steps (STEP env): code (extract the bundle over /content/mylab, check flags, write provenance), data (copy the 002 cache and the 6 runs' hydra.yaml, train_manifest.json, model_latest.pth to local disk; resumable, size-checked),
prep, extract (RUN=<cond>:<seed>, skipped when a valid result exists, partial files removed), analyze (needs 6 valid extractions), pack (per-file sha256 manifest + tarball sha256).
COMPUTE CAP: the user's cap is 3 CU actually used. The driver cannot read CU; it prints the cumulative seconds of the logged steps (/content/timing_main021.jsonl) at every step. Check the CU balance in Colab by hand and stop when 3 CU are used."""
import json, os, shutil, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', '')
RUN = os.environ.get('RUN', '')
R = '/content/mylab'; EXP = R + '/experiments/021_c3_decompose'; VENV = '/content/venv021'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'
DRIVE = '/content/drive/MyDrive/exp002_work'
CACHE_SRC = DRIVE + '/exp002_cache/q1_tokens'
CACHE_DST = '/content/cache002_full/q1_tokens'
CKPT_DST = '/content/dinowm/train_runs/outputs'
TIMING = '/content/timing_main021.jsonl'
PROV = '/content/provenance.json'
OK = '/content/SETUP_OK'
sys.path.insert(0, EXP + '/src')


def sh(cmd, env=None, cwd=None):
    print('$', cmd, flush=True)
    with subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        assert p.stdout is not None
        for l in p.stdout:
            print(l, end='')
        return p.wait()


def prov():
    if not os.path.exists(PROV):
        return {}
    with open(PROV, encoding='utf-8') as f:
        return json.load(f)


def env_for_run():
    p = prov()
    return dict(os.environ, DINO_WORK='/content/dinowm', EXP002_CACHE='/content/cache002_full', EXP021_CACHE='/content/cache021_main', DINO_TRAIN='/content/dinowm/train_runs', ACWM_PHYS_SRC=SRC,
                WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg', PATH=VENV + '/bin:' + os.environ['PATH'], VIRTUAL_ENV=VENV,
                EXP021_GIT_COMMIT=p.get('git_commit', ''), EXP021_CODE_BUNDLE_SHA256=p.get('code021_sha256', ''))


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


def load_cfg20():
    import yaml
    with open(R + '/experiments/020_spatial_drift/config.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run(stage, *a):
    t0 = time.time()
    rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), env_for_run(), EXP)
    tlog({'stage': stage, 'args': list(a), 'rc': rc, 'seconds': round(time.time() - t0, 1)})
    return rc


if STEP not in ('code', 'data', 'prep', 'extract', 'analyze', 'pack'):
    die('STEP must be one of code, data, prep, extract, analyze, pack')
if not os.path.exists(OK):
    die('SETUP_OK marker missing: colab_cli_smoke.py setup did not finish successfully')
print('cumulative logged seconds so far: %.1f (cap: 3 CU, check the CU balance by hand)' % cum_seconds(), flush=True)

if STEP == 'code':
    gc = os.environ.get('GIT_COMMIT', '').strip()
    if not gc:
        die('GIT_COMMIT env string missing (pass --env GIT_COMMIT=<commit of the bundled code>)')
    if not os.path.exists('/content/code021.tgz'):
        die('/content/code021.tgz not uploaded')
    if not os.path.isdir(R):
        die('smoke setup has not been done (%s missing)' % R)
    with tarfile.open('/content/code021.tgz') as tf:
        tf.extractall('/content')
    from exp021 import driver as D
    sha = D.sha256('/content/code021.tgz')
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': gc, 'code021_sha256': sha, 'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    bad = D.flag_problems(load_cfg(), load_cfg20())
    if bad:
        die('; '.join(bad))
    print('code updated; flags ok; provenance', prov(), flush=True)
    sys.exit(0)

from exp021 import driver as D
cfg = load_cfg()
if STEP != 'pack':
    bad = D.flag_problems(cfg, load_cfg20())
    if bad:
        die('; '.join(bad))
    if not prov().get('git_commit') or not prov().get('code021_sha256'):
        die('provenance missing: run STEP=code with GIT_COMMIT first')
if STEP == 'data' and not os.path.isdir(DRIVE):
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
    if not D.disk_ok(free, need + 1.0e9):
        die('not enough free disk in /content: need %.2f GB x1.15, free %.2f GB' % ((need + 1e9) / 1e9, free / 1e9))
    if os.path.exists('/content/drive_copy_manifest_main021.json'):
        with open('/content/drive_copy_manifest_main021.json', encoding='utf-8') as f_man:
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
        os.replace(tmp, d)
        dt = time.time() - t0
        man[d] = {'bytes': sz, 'sha256': D.sha256(d), 'copy_seconds': round(dt, 2), 'MB_per_s': round(sz / 1e6 / max(dt, 1e-9), 2)}
        with open('/content/drive_copy_manifest_main021.json', 'w', encoding='utf-8') as f_man:
            json.dump(man, f_man, indent=1)
        tlog({'stage': 'copy_from_drive', 'file': d, 'bytes': sz, 'seconds': round(dt, 2)})
    for s, d, f in files:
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
    files = []
    for top in ('results/main', 'logs'):
        for dp, dn, fn in os.walk(EXP + '/' + top):
            files += [os.path.relpath(os.path.join(dp, f), EXP) for f in fn]
    files += [f for f in ('results.json', 'results/attempts.json') if os.path.exists(EXP + '/' + f)]
    man = {f: {'bytes': os.path.getsize(EXP + '/' + f), 'sha256': D.sha256(EXP + '/' + f)} for f in sorted(set(files))}
    for f in ('main/prep_meta.json', 'main/cov.npy', 'main/readout_params.npz'):
        p = '/content/cache021_main/' + f
        if os.path.exists(p):
            man['cache021_main/' + f] = {'bytes': os.path.getsize(p), 'sha256': D.sha256(p)}
    man['_provenance'] = prov()
    with open('/content/pack_manifest_main021.json', 'w', encoding='utf-8') as f_pk:
        json.dump(man, f_pk, indent=1)
    members = '-C %s %s -C /content timing_main021.jsonl provenance.json drive_copy_manifest_main021.json pack_manifest_main021.json -C /content/cache021_main main/prep_meta.json main/cov.npy' % (EXP, ' '.join(sorted(set(files))))
    rc = sh('tar --exclude="*.pth" --exclude="tokens_dino.npy" --exclude="frames_u8.npy" -czf /content/out021_main.tgz ' + members)
    print('PACK_SHA256', D.sha256('/content/out021_main.tgz'), flush=True)
    sh('ls -l /content/out021_main.tgz; du -sh %s/results/main' % EXP)
    sys.exit(rc)
