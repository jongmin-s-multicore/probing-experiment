#!/usr/bin/env python3
"""Regenerate colab/exp018_colab.ipynb:   python3 colab/build_notebook.py     (run again after ANY code change)
The notebook has NO embedded code: cell A3 git-clones the public repo (REPO_URL, REPO_REF in cell A2); the ref must contain 002 {src, config.yaml, colab/}, 004 {src, config.yaml, colab/exp045_tools.py} and 018.
Approval flags (all False): APPROVED_STAGE0_018 (0-stage GPU work: 1 epoch smoke x 2 arms, token cache, (g)) and APPROVED_MAIN_TRAIN_018 (the 10-run training; NOT part of the 0-stage task, keep False).
Local paths (/content/mylab018, /content/venv018, /content/cache018) and the Drive output (MyDrive/exp018_work) do not overlap with other experiments' notebooks. UNVERIFIED on Colab."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


C = []
C.append(md(r'''
# Experiment 018 (size oracle conditioning, arm N vs arm O): 0-stage on Colab (L4)
Order: **A** setup, **B** CPU checks (check, manifest, selftest), **D** approval flags, **E** 0-stage (f) 1-epoch smoke of both arms + checks, **F** (g) sd of E12 over the three 002 (b) checkpoints (inference only), **G** copy to Drive, **H** main training (gated, NOT part of the 0-stage).
Everything is idempotent. Nothing here interprets results. All of it is UNVERIFIED on Colab until run (written on a CPU machine).
Read-only inputs on Drive: `exp002_work/train_runs/outputs/exp002_multi_60_ind_160_s{0,1,2}/` (hydra.yaml, train_manifest.json, checkpoints/model_latest.pth) and the cloth_sim dataset. Output: `MyDrive/exp018_work/`.
'''))
C.append(code(r'''
# A1. GPU / disk
import sys, subprocess, os
def sh(cmd, cwd=None, env=None):
    env = dict(os.environ if env is None else env, MPLBACKEND='Agg')
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    return p.wait()
sh('nvidia-smi'); print(sys.version); sh('df -h /content | tail -1'); sh('nproc; free -g | head -2')
'''))
C.append(code(r'''
# A2. SETTINGS. Mount Drive, check the paths for YOUR Drive.
import os
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive'
WORK002 = os.environ.get('EXP002_WORK_ROOT', DRIVE + '/exp002_work')      # READ-ONLY
WORK018 = os.environ.get('EXP018_WORK_ROOT', DRIVE + '/exp018_work')      # OUTPUT: train_runs_018/, results/, logs/, cache018/
DATA_SRC = os.environ.get('EXP002_DRIVE_MOUNT_SRC', DRIVE + '/dino-wm-videos/[data]/[cloth-sim] cloth_move')
REPO_URL = 'https://github.com/jongmin-s-multicore/probing-experiment.git'
REPO_REF = 'master'            # branch or commit hash. The 018 code must be committed and pushed by the human before this works.
os.makedirs(WORK018, exist_ok=True)
for k, v in (('WORK002', WORK002), ('WORK018', WORK018), ('DATA_SRC', DATA_SRC)):
    print('%-8s = %s exists=%s' % (k, v, os.path.exists(v)))
for s in (0, 1, 2):
    p = '%s/train_runs/outputs/exp002_multi_60_ind_160_s%d/checkpoints/model_latest.pth' % (WORK002, s)
    print('002 (b) seed %d checkpoint exists=%s' % (s, os.path.exists(p)))
'''))
C.append(code(r'''
# A3. Code: git clone of REPO_URL at REPO_REF.
import json, os, subprocess
REPO = '/content/mylab018'; EXPS = REPO + '/experiments'
EXP002, EXP004, EXP018 = EXPS + '/002_single_size_sweep', EXPS + '/004_depth_truncation', EXPS + '/018_size_oracle_cond'
def git(*a):
    r = subprocess.run(['git', '-C', REPO] + list(a), capture_output=True, text=True); assert r.returncode == 0, r.stderr; return r.stdout.strip()
if not os.path.isdir(REPO + '/.git'):
    r = subprocess.run(['git', 'clone', REPO_URL, REPO], capture_output=True, text=True); assert r.returncode == 0, r.stderr
else:
    git('fetch', '--tags', '--force', 'origin', '+refs/heads/*:refs/remotes/origin/*')
tgt = 'origin/' + REPO_REF if subprocess.run(['git', '-C', REPO, 'rev-parse', '--verify', '-q', 'origin/' + REPO_REF + '^{commit}'], capture_output=True).returncode == 0 else REPO_REF
git('checkout', '--force', '--detach', tgt)
HEAD = git('rev-parse', 'HEAD'); print('code at', HEAD)
json.dump({'repo_url': REPO_URL, 'requested_ref': REPO_REF, 'git_head': HEAD}, open(WORK018 + '/code_version.json', 'w'), indent=1)
for p in (EXP002 + '/config.yaml', EXP002 + '/colab/train_resume.patch', EXP002 + '/colab/requirements_colab.txt', EXP004 + '/colab/exp045_tools.py', EXP018 + '/run.py', EXP018 + '/config.yaml', EXP018 + '/src/exp018/stages.py'):
    assert os.path.isfile(p), 'missing in this ref: ' + p
sys.path.insert(0, EXP004 + '/colab')
import importlib, exp045_tools as T; importlib.reload(T)
'''))
C.append(code(r'''
# A4. uv venv (python 3.9) with the 002 pins (Colab has no conda: documented exception, same as 002..017).
import hashlib
VENV = '/content/venv018'; PY = VENV + '/bin/python'
REQ = EXP002 + '/colab/requirements_colab.txt'
MARK = VENV + '/.exp018_ok_' + hashlib.sha256(open(REQ, 'rb').read()).hexdigest()[:12]
if not os.path.exists(MARK):
    assert sh('pip install -q uv') == 0
    if not os.path.exists(PY): assert sh('uv venv --python 3.9 %s' % VENV) == 0
    assert sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s' % (PY, REQ)) == 0
    open(MARK, 'w').write('ok\n')
CHK = "import sys,pkg_resources,torch,numpy,cv2,decord,hydra,yaml,wandb;print(sys.version.split()[0],'torch',torch.__version__,torch.cuda.is_available())"
assert sh('%s -c "%s"' % (PY, CHK)) == 0
'''))
C.append(code(r'''
# A5. ACWM-Phys checkout at the pinned commit + 002 resume patch on train.py (same as the 002 notebook cell 5).
import re
COMMIT = re.search(r'commit:\s*"([0-9a-f]{40})"', open(EXP002 + '/config.yaml').read()).group(1)
SRC = '/content/dinowm/acwm_phys_src'
if not os.path.isdir(SRC + '/.git'):
    os.makedirs(os.path.dirname(SRC), exist_ok=True)
    subprocess.run(['git', 'clone', '--no-checkout', 'https://github.com/jongmin-s-multicore/thread0.git', SRC], check=True)
    subprocess.run(['git', '-C', SRC, 'checkout', '--detach', COMMIT], check=True)
assert subprocess.run(['git', '-C', SRC, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() == COMMIT
PATCH = EXP002 + '/colab/train_resume.patch'
if subprocess.run(['git', '-C', SRC, 'apply', '--reverse', '--check', PATCH], capture_output=True).returncode == 0: print('resume patch already applied')
else: subprocess.run(['git', '-C', SRC, 'apply', PATCH], check=True); print('resume patch applied')
dirty = [d for d in subprocess.run(['git', '-C', SRC, 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.split('\n') if d.strip()]
assert dirty == [' M train.py'], dirty
'''))
C.append(code(r'''
# A6. Environment, data (copied from the mounted Drive), Drive-backed results/logs.
import shutil
base_env = dict(os.environ)
base_env.update({'DINO_WORK': '/content/dinowm', 'DATASET_DIR': '/content/dinowm/data', 'EXP018_DATA': '/content/dinowm/data/cloth_sim',
                 'EXP018_TRAIN': WORK018 + '/train_runs_018', 'DINO_TRAIN': WORK002 + '/train_runs', 'EXP018_CACHE': '/content/cache018', 'ACWM_PHYS_SRC': SRC,
                 'WANDB_MODE': 'disabled', 'HYDRA_FULL_ERROR': '1', 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg', 'PATH': VENV + '/bin' + os.pathsep + os.environ['PATH'], 'VIRTUAL_ENV': VENV})
print(T.link_dirs(WORK018, EXP018, ('results', 'logs', 'manifests')))
# data: only the splits 018 uses (3 train + 9 test); uses 002's own mount copier (verified by file counts there)
sys.path.insert(0, EXP002 + '/src')
from exp002 import common as C2, drive as DR
cfg2 = C2.load_config(EXP002 + '/config.yaml')
p2 = {'data_root': __import__('pathlib').Path('/content/dinowm/data/cloth_sim')}
splits = ['a060_train', 'ind_train', 'a160_train'] + ['%s_test' % l for l in ('a026', 'a040', 'a060', 'a080', 'ind', 'a125', 'a160', 'a200', 'a248')]
src = DR.find_mount_src(cfg2, splits, mount='/content/drive')
print('data source folder:', src)
assert src is not None, 'dataset splits not found under the Drive mount; fix DATA_SRC in A2'
assert DR.copy_from_mount(cfg2, p2, splits, src) == 0
def run018(stage, extra=(), dry=False, timing='timing_main.json'):
    rec = T.run_stage(PY, EXP018, stage, list(extra) + (['--dry-run'] if dry else []), base_env, timing_file=None if dry else WORK018 + '/' + timing, label='018:%s %s' % (stage, ' '.join(extra)))
    if rec['rc'] == 4 and not dry: raise SystemExit('PREFLIGHT FAILED (exit 4, no attempt consumed): read the PREFLIGHT ERROR line above')
    T.require_ok(rec, EXP018 + '/results'); return rec
'''))
C.append(md('# B. CPU checks'))
C.append(code(r'''
run018('check'); run018('manifest'); rec = run018('selftest'); print('selftest %.0f s' % rec['seconds'])
'''))
C.append(md('# D. Approval flags (CLAUDE.md: GPU runs need a human; the user approved the 0-stage on 2026-11-18, the flag must still be set here)'))
C.append(code(r'''
APPROVED_STAGE0_018 = False        # 1-epoch smoke of arms N and O (16 episodes/level), token cache, (g)
APPROVED_MAIN_TRAIN_018 = False    # the 10 main runs: NOT part of the 0-stage task. Leave False until a human has read the 0-stage report.
print(APPROVED_STAGE0_018, APPROVED_MAIN_TRAIN_018)
'''))
C.append(md('# E. 0-stage (f): 1 epoch smoke of both arms, then checks (a)-(e)'))
C.append(code(r'''
if not APPROVED_STAGE0_018: print('사람 승인 필요 (APPROVED_STAGE0_018 = False): nothing run.')
else:
    for arm in ('N', 'O'): run018('train', ['--arm', arm, '--seed', '0', '--smoke'], timing='timing_stage0.json')
    run018('cache', ['--smoke', '--from-run', 'exp018smoke_N_s0'], timing='timing_stage0.json')
    for arm in ('N', 'O'): run018('evaluate', ['--arm', arm, '--seed', '0', '--smoke'], timing='timing_stage0.json')
    run018('smoke_checks', ['--smoke'], timing='timing_stage0.json')
'''))
C.append(md('# F. 0-stage (g): sd of E12 over the 002 (b) checkpoints (inference only)'))
C.append(code(r'''
if not APPROVED_STAGE0_018: print('사람 승인 필요 (APPROVED_STAGE0_018 = False): nothing run.')
else:
    run018('cache', ['--from-run', WORK002 + '/train_runs/outputs/exp002_multi_60_ind_160_s0'], timing='timing_stage0.json')
    run018('stage0_g', timing='timing_stage0.json')
    print(open(EXP018 + '/results/stage0_g.json').read()[:3000])
'''))
C.append(md('# G. Copy small outputs (results/, logs/ are already on Drive through the symlinks). Token cache stays local (3.5 GB).'))
C.append(code(r'''
print(sorted(os.listdir(EXP018 + '/results'))); print(WORK018)
'''))
C.append(md('# H. Main training (10 runs). NOT part of the 0-stage task. Gate APPROVED_MAIN_TRAIN_018.'))
C.append(code(r'''
# Sequential, resumable (colab_tools.py prepare before each attempt; at most 3 consecutive failures per run, then stop). Re-run this cell after a disconnect.
if not APPROVED_MAIN_TRAIN_018: print('사람 승인 필요 (APPROVED_MAIN_TRAIN_018 = False): nothing run.')
else:
    CT = EXP002 + '/colab/colab_tools.py'
    for seed in (0, 1, 2, 3, 4):
        for arm in ('N', 'O'):
            name = 'exp018_%s_s%d' % (arm, seed)
            if os.path.exists('%s/train_runs_018/outputs/%s/DONE' % (WORK018, name)): continue
            for attempt in range(3):
                sh('%s %s prepare --train-root %s/train_runs_018 --run %s' % (PY, CT, WORK018, name), env=base_env)
                rec = T.run_stage(PY, EXP018, 'train', ['--arm', arm, '--seed', str(seed)], base_env, timing_file=WORK018 + '/timing_main.json', label='018:train %s' % name)
                if rec['rc'] == 0: break
            else:
                raise SystemExit('%s failed 3 times in a row: stop and report (CLAUDE.md)' % name)
            sh('%s %s prune --train-root %s/train_runs_018' % (PY, CT, WORK018), env=base_env)
'''))

nb = {"cells": C, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "exp018_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", HERE / "exp018_colab.ipynb", len(C), "cells")
