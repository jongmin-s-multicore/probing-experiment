#!/usr/bin/env python3
"""Regenerate colab/exp017_colab.ipynb:   python3 colab/build_notebook.py     (run again after ANY code change)
Colab-ready notebook for experiment 017 (anchor tokens + spring length preservation). It contains NO embedded code: cell A3 git-clones the PUBLIC repo (REPO_URL) and checks out REPO_REF (cell A2).
Every GPU cell is behind an approval flag that defaults to False (CLAUDE.md: GPU experiments need a human). NOTHING in this notebook has been run (written on a CPU-only machine, no GPU, no Drive).
GPU stages in order: tracks (CoTracker on 1800 videos) -> stage1 (smoke forward/backward per variant) -> pilot (lambda grid, short) -> main training (7 variants x 3 seeds) -> evaluate (+ random-init controls).
CPU stages (check, cost, manifest, analyze, aggregate, selftest) run in the same notebook only for convenience; they can also run locally."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


C = []
C.append(md(r'''
# Experiment 017 (anchor tokens + spring length preservation on DINO-WM): Colab notebook
**Status: written, never run.** Design: `notes/specs/anchor_spring_design.md`; hypotheses: `notes/hypotheses.md` "후보 N"; decisions and open items: `experiments/017_anchor_spring/CHANGES.md` ("확인 필요").
Cells: **A** setup, **B** CPU checks, **C** GPU `tracks` (CoTracker pseudo ground truth for 1800 episodes), **D** GPU `stage1` (smoke + cost), **E** GPU pilot (lambda grid), **F** GPU main training, **G** GPU evaluate (+ random-init controls), **H** CPU analysis, **I** copy to Drive.
Every GPU cell checks its own approval flag in cell A2 (all `False` by default). `config.yaml` keeps `pilot: true`; the human sets it to false and fixes `loss.chosen` (lambda values) and the thresholds before the main run.
Estimates (추정, not measured): see README "GPU 단계와 규모". Stage 1 measures the real step time and VRAM first.
'''))

C.append(code(r'''
# A1. GPU / Python / disk
import sys, subprocess, os
def sh(cmd, cwd=None, env=None):
    env = dict(os.environ if env is None else env, MPLBACKEND='Agg')
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    return p.wait()
sh('nvidia-smi')
print(sys.version)
sh('df -h /content | tail -1')
'''))

C.append(code(r'''
# A2. SETTINGS. Mount Drive and check the paths. APPROVED_* flags: a human sets True per stage (CLAUDE.md: GPU / cost needs approval).
import os
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive'
WORK002 = os.environ.get('EXP002_WORK_ROOT', DRIVE + '/exp002_work')     # READ-ONLY: exp002_cache/q1_tokens (tokens, mask_feat, frames_u8, actions_raw), train_runs (002 (b) checkpoints, reproduction check only)
WORK017 = os.environ.get('EXP017_WORK_ROOT', DRIVE + '/exp017_work')     # OUTPUT (persistent): cache017/ (tracks, runs, rollouts), results/, logs/
DATA_SRC = os.environ.get('EXP002_DRIVE_MOUNT_SRC', DRIVE + '/dino-wm-videos/[data]/[cloth-sim] cloth_move')
REPO_URL = 'https://github.com/jongmin-s-multicore/probing-experiment.git'     # PUBLIC repository (cloned in A3)
REPO_REF = 'master'          # branch or commit hash. Use a commit hash for an exactly reproducible run
GITHUB_TOKEN = None
LOCAL_CACHE = '/content/cache017'            # fast local disk; synced to WORK017/cache017 by cell I (and before/after each run)
APPROVED_GPU_017 = False     # master switch: nothing below runs on GPU while False
APPROVED_TRACKS = False      # C: CoTracker on 1800 videos
APPROVED_STAGE1 = False      # D: smoke forward/backward per variant
APPROVED_PILOT = False       # E: lambda grid, short runs
APPROVED_MAIN = False        # F: main training (needs pilot: false in config and loss.chosen set by the human)
APPROVED_EVAL = False        # G: rollouts, decoded masks, random-init controls
VARIANTS = ['M0', 'M1', 'M2', 'M3', 'M2-rand', 'M2-nosup', 'M3-remask']
SEEDS = [0, 1, 2]
os.makedirs(WORK017, exist_ok=True)
for k, v in (('WORK002', WORK002), ('WORK017', WORK017), ('DATA_SRC', DATA_SRC)):
    print('%-8s = %s exists=%s' % (k, v, os.path.exists(v)))
'''))

C.append(code(r'''
# A3. Code: git clone of the PUBLIC repo at REPO_REF. No embedded snapshot. Records HEAD.
import json, os, subprocess
REPO = '/content/mylab017'
EXPS = REPO + '/experiments'
EXP002, EXP004, EXP017 = EXPS + '/002_single_size_sweep', EXPS + '/004_depth_truncation', EXPS + '/017_anchor_spring'
def git(*a, check=True):
    r = subprocess.run(['git', '-C', REPO] + list(a), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError('git %s failed: %s' % (' '.join(a[:2]), r.stderr.replace(GITHUB_TOKEN or '@@none@@', '***')))
    return r.stdout.strip()
clone_url = REPO_URL if not GITHUB_TOKEN else REPO_URL.replace('https://', 'https://%s@' % GITHUB_TOKEN)
if not os.path.isdir(REPO + '/.git'):
    r = subprocess.run(['git', 'clone', clone_url, REPO], capture_output=True, text=True)
    assert r.returncode == 0, 'clone failed: ' + r.stderr.replace(GITHUB_TOKEN or '@@none@@', '***')
else:
    git('remote', 'set-url', 'origin', clone_url)
    git('fetch', '--tags', '--force', 'origin', '+refs/heads/*:refs/remotes/origin/*')
git('remote', 'set-url', 'origin', REPO_URL)
target = 'origin/' + REPO_REF if subprocess.run(['git', '-C', REPO, 'rev-parse', '--verify', '-q', 'origin/' + REPO_REF + '^{commit}'], capture_output=True).returncode == 0 else REPO_REF
git('checkout', '--force', '--detach', target)
HEAD_SHA = git('rev-parse', 'HEAD')
CODE_VERSION = {'repo_url': REPO_URL, 'requested_ref': REPO_REF, 'git_head': HEAD_SHA, 'head_subject': git('log', '-1', '--format=%s'), 'head_date': git('log', '-1', '--format=%cI')}
print('code at HEAD', HEAD_SHA, '(ref %s)' % REPO_REF)
os.makedirs(WORK017, exist_ok=True)
json.dump(CODE_VERSION, open(WORK017 + '/code_version.json', 'w'), indent=1)
for p in (EXP002 + '/run.py', EXP002 + '/config.yaml', EXP002 + '/src/exp002/data.py', EXP002 + '/colab/requirements_colab.txt', EXP004 + '/colab/exp045_tools.py', EXP004 + '/colab/requirements_colab_extra.txt',
          EXP017 + '/run.py', EXP017 + '/config.yaml', EXP017 + '/src/exp017/stages.py', EXP017 + '/src/exp017/gpu_stages.py', EXP017 + '/src/exp017/core.py', EXP017 + '/CHANGES.md'):
    assert os.path.isfile(p), 'missing in this ref: ' + p + ' (commit and push the code, or fix REPO_REF)'
import sys
sys.path.insert(0, EXP004 + '/colab')
import importlib, exp045_tools as T
importlib.reload(T)
'''))

C.append(code(r'''
# A4. Python environment (uv venv 3.9, 002 pins + 004 extras). Colab has no conda: documented exception to CLAUDE.md (same as 002..016 notebooks). CoTracker needs only torch/numpy/einops (all in the pins).
USE_SYSTEM_PYTHON = False
VENV = '/content/venv017'
import hashlib, os, sys
REQ = [EXP002 + '/colab/requirements_colab.txt', EXP004 + '/colab/requirements_colab_extra.txt']
if USE_SYSTEM_PYTHON:
    PY = sys.executable
else:
    PY = VENV + '/bin/python'
    MARK = VENV + '/.exp017_ok_' + hashlib.sha256(b''.join(open(r, 'rb').read() for r in REQ)).hexdigest()[:12]
    if not os.path.exists(MARK):
        assert sh('pip install -q uv') == 0
        if not os.path.exists(PY):
            assert sh('uv venv --python 3.9 %s' % VENV) == 0
        assert sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s -r %s' % (PY, REQ[0], REQ[1])) == 0
        open(MARK, 'w').write('ok\n')
CHK = "import sys,torch,numpy,cv2,decord,hydra,omegaconf,einops,yaml;print(sys.version.split()[0],'torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.is_available(),'numpy',numpy.__version__)"
assert sh('%s -c "%s"' % (PY, CHK)) == 0, 'environment check failed'
'''))

C.append(code(r'''
# A5. ACWM-Phys checkout at the pinned commit (== 002 config code.commit). Unmodified (no resume patch: 017 has its own training loop with resume).
import re, subprocess, os
COMMIT = re.search(r'commit:\s*"([0-9a-f]{40})"', open(EXP002 + '/config.yaml').read()).group(1)
SRC = '/content/dinowm/acwm_phys_src'
if not os.path.isdir(SRC + '/.git'):
    os.makedirs(os.path.dirname(SRC), exist_ok=True)
    subprocess.run(['git', 'clone', '--no-checkout', 'https://github.com/jongmin-s-multicore/thread0.git', SRC], check=True)
    subprocess.run(['git', '-C', SRC, 'checkout', '--detach', COMMIT], check=True)
head = subprocess.run(['git', '-C', SRC, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
assert head == COMMIT, (head, COMMIT)
print('ACWM source at', head)
'''))

C.append(code(r'''
# A6. Environment variables, Drive-backed results/logs, stage helper, cache sync helpers.
import os, json, shutil
os.makedirs(LOCAL_CACHE, exist_ok=True)
DATASET_DIR = '/content/dinowm/data'
base_env = dict(os.environ)
base_env.update({
    'DINO_WORK': '/content/dinowm', 'DATASET_DIR': DATASET_DIR, 'EXP017_DATA': DATASET_DIR + '/cloth_sim',      # 002 data download puts <split>/ under DATASET_DIR/cloth_sim
    'DINO_TRAIN': WORK002 + '/train_runs', 'EXP002_CACHE': WORK002 + '/exp002_cache', 'EXP017_CACHE': LOCAL_CACHE,
    'ACWM_PHYS_SRC': SRC, 'WANDB_MODE': 'disabled', 'HYDRA_FULL_ERROR': '1', 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg',
    'EXP002_WORK_ROOT': WORK002, 'EXP002_DATA_MODE': 'mount', 'EXP002_DRIVE_MOUNT_SRC': DATA_SRC,
    'PATH': os.path.dirname(PY) + os.pathsep + os.environ['PATH'],
})
if not USE_SYSTEM_PYTHON:
    base_env['VIRTUAL_ENV'] = VENV
print('017:', T.link_dirs(WORK017, EXP017, ('results', 'logs')))
def run017(stage, extra=(), dry=False, label=None):
    args = list(extra) + (['--dry-run'] if dry else [])
    rec = T.run_stage(PY, EXP017, stage, args, base_env, timing_file=None if dry else WORK017 + '/timing_main.json', label=label or ('017:%s%s' % (stage, '(dry)' if dry else '')))
    if rec['rc'] == 4 and not dry:
        raise SystemExit('PREFLIGHT FAILED (exit code 4, NO attempt consumed). Read the "PREFLIGHT ERROR" line above / log %s, fix the input, run this cell again.' % rec['log'])
    if rec['rc'] == 3 and not dry:
        raise SystemExit('CONFIG VALUE NULL (exit code 3): a human must set it in config.yaml (e.g. loss.chosen after the pilot). Log %s' % rec['log'])
    T.require_ok(rec, EXP017 + '/results')
    return rec
def sync_down():      # Drive -> local (resume after a disconnect)
    src = WORK017 + '/cache017'
    if os.path.isdir(src):
        shutil.copytree(src, LOCAL_CACHE, dirs_exist_ok=True)
def sync_up():        # local -> Drive (checkpoints, tracks, rollouts). Large; run after every finished unit.
    shutil.copytree(LOCAL_CACHE, WORK017 + '/cache017', dirs_exist_ok=True, ignore=shutil.ignore_patterns('torch_home', 'venv_stage0'))
sync_down()
def need_gpu(flag, name):
    if not (APPROVED_GPU_017 and flag):
        print('사람 승인 필요(CLAUDE.md): %s -> APPROVED_GPU_017 and the stage flag must both be True. Nothing was run.' % name)
        return False
    return True
'''))

C.append(code(r'''
# A7. Data -> local /content (002 download stage: copy from the mounted Drive or the tar archive; verifies mp4 counts). Idempotent; complete splits are skipped.
assert sh('%s run.py download' % PY, cwd=EXP002, env=base_env) == 0, 'download/copy failed; read the lines above'
'''))

C.append(md(r'''
# B. CPU checks (no GPU work)
'''))

C.append(code(r'''
# B1. check (prerequisites + verified assumptions), cost (params / FLOPs of the anchor module), manifest, selftest. `check` returns exit 4 when a prerequisite (e.g. tracks) is still missing: that is expected before C.
r = T.run_stage(PY, EXP017, 'check', [], base_env, timing_file=WORK017 + '/timing_main.json', label='017:check')
print('check rc =', r['rc'], '(4 = some prerequisite missing; expected before the tracks stage)')
run017('cost')
run017('manifest')
run017('selftest')
'''))

C.append(md(r'''
# C. GPU: `tracks` (CoTracker3 offline, 65 frames x K=32 anchors per episode, 1800 episodes = 900 train-part + 900 test; resumable; needs `APPROVED_GPU_017` and `APPROVED_TRACKS`)
'''))

C.append(code(r'''
# C1. Smoke: 4 episodes into cache017/tracks_smoke (separate folder, no DONE marker). Records seconds/episode in tracks_smoke/meta.json: the input of the full-run time estimate.
if need_gpu(APPROVED_TRACKS, 'tracks smoke (4 videos)'):
    run017('tracks', ['--max-episodes', '4'], label='017:tracks(smoke 4 eps)')
    print(open(LOCAL_CACHE + '/tracks_smoke/meta.json').read())
'''))

C.append(code(r'''
# C2. Full run (1800 videos, resumable via tracks/progress.json). Run only after reading the smoke timing.
if need_gpu(APPROVED_TRACKS, 'tracks full (1800 videos)'):
    run017('tracks', label='017:tracks(full)')
    sync_up()
'''))

C.append(md(r'''
# D. GPU: `stage1` (a few optimizer steps per variant on the first 3 episodes; VRAM + seconds/step; needs `APPROVED_STAGE1`)
'''))

C.append(code(r'''
# D1. Smoke forward/backward for every variant. Tracked variants need the tracks of the first episodes (cell C smoke is enough). Writes results/stage1.json (also on Drive via the results symlink).
if need_gpu(APPROVED_STAGE1, 'stage1 smoke'):
    for v in VARIANTS:
        run017('stage1', ['--variant', v, '--max-episodes', '3', '--max-steps', '5'], label='017:stage1:%s' % v)
    print(open(EXP017 + '/results/stage1.json').read()[:3000])
'''))

C.append(md(r'''
# E. GPU: pilot (Stage 2): lambda grid {0.1, 1, 10}^2 for M3 (9 runs) + seed-to-seed sd (M0, M3 seeds 0 and 1), short (`train.pilot_epochs`); needs `APPROVED_PILOT`
'''))

C.append(code(r'''
# E1. Pilot runs (tag pilot_*). The human reads epoch_logs.jsonl (val_unit_objective and components) and writes the chosen lambdas to config.yaml loss.chosen and the thresholds to notes/hypotheses.md BEFORE main results.
import itertools
if need_gpu(APPROVED_PILOT, 'pilot lambda grid (9 short M3 runs + M0/M3 seed 1)'):
    grid = [0.1, 1, 10]
    for lc, ls in itertools.product(grid, grid):
        run017('train', ['--variant', 'M3', '--seed', '0', '--lambda-c', str(lc), '--lambda-s', str(ls), '--pilot'], label='017:pilot:M3:c%s:s%s' % (lc, ls))
        sync_up()
    run017('train', ['--variant', 'M0', '--seed', '0', '--pilot'], label='017:pilot:M0:s0'); sync_up()
    run017('train', ['--variant', 'M0', '--seed', '1', '--pilot'], label='017:pilot:M0:s1'); sync_up()
'''))

C.append(md(r'''
# F. GPU: main training (7 variants x 3 seeds = 21 runs; needs `APPROVED_MAIN`, `pilot: false`, `loss.chosen` set). Resumes from the last epoch checkpoint after a disconnect.
'''))

C.append(code(r'''
# F1. Main training loop. Skips runs with DONE. lambda values come from config loss.chosen (null -> exit 3, nothing trained).
import yaml
cfgy = yaml.safe_load(open(EXP017 + '/config.yaml'))
if need_gpu(APPROVED_MAIN, 'main training (21 runs)'):
    assert cfgy['pilot'] is False, 'config.yaml pilot is still true: the human changes it for the main run'
    for s in SEEDS:
        for v in VARIANTS:
            run017('train', ['--variant', v, '--seed', str(s)], label='017:train:%s:s%d' % (v, s))
            sync_up()
'''))

C.append(md(r'''
# G. GPU: evaluate (rollout 12 steps from frame 0 on the 900 test episodes, teacher-forced next-z, decoded predicted masks) + random-init controls; needs `APPROVED_EVAL`
'''))

C.append(code(r'''
if need_gpu(APPROVED_EVAL, 'evaluate (rollouts + controls)'):
    for s in SEEDS:
        for v in VARIANTS:
            run017('evaluate', ['--variant', v, '--seed', str(s)], label='017:evaluate:%s:s%d' % (v, s))
        run017('evaluate', ['--control', 'random_init', '--seed', str(s)], label='017:evaluate:randinit:s%d' % s)
        sync_up()
'''))

C.append(md(r'''
# H. CPU analysis, I. copy to Drive
'''))

C.append(code(r'''
run017('analyze')
run017('aggregate')
sync_up()
print(open(EXP017 + '/results/results.json').read()[:4000])
'''))

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                               "generated": time.strftime("%F %T")}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "exp017_colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", HERE / "exp017_colab.ipynb", len(C), "cells")
