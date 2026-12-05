"""Driver for the 023 MAIN run on the SAME Colab session as the smoke (setup of colab_cli_smoke.py must have succeeded: /content/SETUP_OK, venv, thread0 checkout).
Only run after the smoke-success rule (notes/hypotheses.md candidate S) held and config.yaml has pilot: false and approved.gpu_main: true (this driver refuses otherwise).
Steps (STEP env):
  code  : extract the new bundle (/content/code023_main.tgz) over /content/mylab, flag check, provenance
  data  : extract /content/main_inputs023.tar (full cloth_sim + 3 base checkpoints) to /content
  launch: start the whole chain DETACHED on the VM (nohup, STEP=chain): check, manifest, cache train/eval, then for seed 0,1,2 x arm N-ft,Q,Q-obj train + evaluate (each stage retried by this
          chain at most 3 times; run.py itself also caps attempts at 3), aggregate. Logs to /content/main023.log; timing /content/timing_main023.jsonl; marker /content/MAIN_DONE or /content/MAIN_FAILED
  status: print the tail of the log and markers (short call; use it for polling)
  pack  : tar results.json, results/, logs/ (no caches, no finetuned weights) -> /content/out023_main.tgz
The chain is resumable (cache DONE markers, train checkpoints every 500 steps, evaluate outputs): re-running launch continues."""
import glob, hashlib, json, os, subprocess, sys, tarfile, time

STEP = os.environ.get('STEP', '')
R = '/content/mylab'; EXP = R + '/experiments/023_phys_query'; VENV = '/content/venv023'; PY = VENV + '/bin/python'
SRC = '/content/dinowm/acwm_phys_src'
OK, DONE, FAILED = '/content/SETUP_OK', '/content/MAIN_DONE', '/content/MAIN_FAILED'
TIMING, LOG, PROV = '/content/timing_main023.jsonl', '/content/main023.log', '/content/provenance_main023.json'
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


def cfg():
    import yaml
    with open(EXP + '/config.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def need_main_flags():
    c = cfg()
    if c['pilot'] is not False or c['approved']['gpu_main'] is not True:
        print('REFUSED: config.yaml needs pilot: false and approved.gpu_main: true'); sys.exit(2)


def run(stage, *a, tries=3):
    for k in range(1, tries + 1):
        t0 = time.time()
        rc = sh('%s -u run.py %s %s' % (PY, stage, ' '.join(a)), ENV, EXP)
        tlog({'stage': stage, 'args': list(a), 'rc': rc, 'try': k, 'seconds': round(time.time() - t0, 1)})
        if rc == 0:
            return 0
        if rc in (3, 4):
            return rc
    return rc


if STEP == 'code':
    if not os.path.exists(OK):
        print('SETUP_OK missing'); sys.exit(2)
    with tarfile.open('/content/code023_main.tgz') as tf:
        tf.extractall('/content/_new')
    d = [x for x in os.listdir('/content/_new') if os.path.isdir('/content/_new/%s/experiments/023_phys_query' % x)][0]
    sh('cp -a /content/_new/%s/. %s/' % (d, R))
    need_main_flags()
    with open(PROV, 'w', encoding='utf-8') as f_prov:
        json.dump({'git_commit': os.environ.get('GIT_COMMIT', ''), 'code023_main_sha256': sha256('/content/code023_main.tgz'), 'main_inputs_sha256': sha256('/content/main_inputs023.tar') if os.path.exists('/content/main_inputs023.tar') else None,
                   'utc': time.strftime('%F %T', time.gmtime())}, f_prov)
    print('CODE OK')
elif STEP == 'data':
    need_main_flags()
    t0 = time.time()
    with tarfile.open('/content/main_inputs023.tar') as tf:
        tf.extractall('/content')
    sh('du -sh /content/cloth_sim /content/dinowm/train_runs; df -h /content | tail -1')
    tlog({'stage': 'data_extract', 'seconds': round(time.time() - t0, 1)})
elif STEP == 'launch':
    need_main_flags()
    for f in (DONE, FAILED):
        if os.path.exists(f):
            os.remove(f)
    subprocess.Popen('nohup env STEP=chain %s %s/colab/colab_cli_main.py > /dev/null 2>&1 &' % (PY, EXP), shell=True, env=ENV, cwd=EXP)
    print('LAUNCHED')
elif STEP == 'chain':
    need_main_flags()
    sys.stdout = open(LOG, 'a', buffering=1); sys.stderr = sys.stdout
    t00 = time.time()
    seq = [('check',), ('manifest',), ('cache', '--kind', 'train'), ('cache', '--kind', 'eval')]
    for s in (0, 1, 2):
        for arm in ('N-ft', 'Q', 'Q-obj'):
            seq.append(('train', '--arm', arm, '--seed', str(s)))
            seq.append(('evaluate', '--arm', arm, '--seed', str(s)))
    seq.append(('aggregate',))
    for st in seq:
        sh('nvidia-smi --query-gpu=memory.used --format=csv,noheader')
        rc = run(*st)
        if rc != 0:
            with open(FAILED, 'w', encoding='utf-8') as f_fail:
                f_fail.write('stage %s rc %s\n' % (st, rc))
            print('STOPPED at', st, flush=True)
            sys.exit(1)
    tlog({'stage': 'chain_total', 'seconds': round(time.time() - t00, 1)})
    with open(DONE, 'w', encoding='utf-8') as f_done:
        f_done.write('ok\n')
elif STEP == 'status':
    for f in (DONE, FAILED):
        txt = ''
        if os.path.exists(f):
            with open(f, encoding='utf-8') as fh:
                txt = fh.read().strip()
        print(f, os.path.exists(f), txt)
    sh('tail -n 6 %s; tail -n 4 %s; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; pgrep -f "STEP=chain|run.py" | head -3' % (TIMING, LOG))
elif STEP == 'pack':
    sh('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
    sh('cd %s && cp results/results.json results.json 2>/dev/null; tar -czf /content/out023_main.tgz -C %s logs results results.json -C /content timing_main023.jsonl provenance_main023.json main023.log' % (EXP, EXP))
    print('PACK_SHA256', sha256('/content/out023_main.tgz'), flush=True)
else:
    print('bad STEP'); sys.exit(2)
