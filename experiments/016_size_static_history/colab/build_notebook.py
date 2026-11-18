#!/usr/bin/env python3
"""Regenerate colab/exp016_colab.ipynb:   python3 colab/build_notebook.py     (run again after ANY code change)
Only the stage `extract` needs the GPU (small inference: pred_out6 of the (b) checkpoints of train seeds 1 and 2 + random-init predictors). `export_meta` (CPU) reads the 002 Q1 cache
on Drive and writes mask_feat / actions_raw / pixel16 / rows.json. The CPU analysis (stage0, analyze_s1, analyze_s2, aggregate) runs LOCALLY (README), not in this notebook.
The notebook has NO embedded code: cell A3 git-clones the public repo (REPO_URL, REPO_REF in cell A2) and records HEAD. The ref must contain 002 {src, run.py, config.yaml, colab/requirements_colab.txt},
004 {src, config.yaml, colab/exp045_tools.py, colab/requirements_colab_extra.txt}, 005 {src} (016 imports exp005.feats.extract_layers and exp005.branch.pred_out; nothing of them is modified) and 016.
Local paths (/content/mylab016, /content/venv016, /content/cache016) and the Drive output (MyDrive/exp016_work) do not overlap with other experiments' notebooks."""
import json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parents[1]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


C = []
C.append(md(r'''
# Experiment 016 (size: static cue beyond mask features / frame-history identifiability): GPU extraction of the (b) predictor features, seeds 1 and 2
Order: **A** settings + setup (A1 GPU, A2 settings, A3 clone, A4 environment, A5 ACWM source, A6 env vars, A6b metadata.pt, A7 disk), **B** checks (inputs, dry runs), **C** selftest (CPU, synthetic), **D** approval flag,
**E** `export_meta` (CPU: mask features, actions, pixel16 from the 002 Q1 cache), **F** `extract` (GPU, gate `APPROVED_EXTRACT_016`), **G** copy out to Drive.
Every cell is idempotent. `extract` skips seeds whose `extract_s<k>.json` exists; after a disconnect run A and B again.

What runs on the GPU (config `experiments/016_size_static_history/config.yaml` `extract:`, user-approved 2026-11-18 in `notes/hypotheses.md` 016 Confirmation record, **not changed by this notebook**):
for each train seed in `extract.train_seeds` = [1, 2]: load the 002 (b) `multi_60_ind_160` checkpoint (`model_latest`), build the random-init predictor with seed 1234 + train seed, and write the last-context-frame visual tokens of the predictor early-exit output after 6 blocks
(`pred_out6`, same function `exp005.feats.extract_layers` as the 005 `feat` stage, seed 0 came from there) for all 1800 cached episodes x frames [0,1,2,3,8,9,10,11]. Then the patch-mean files `pooled/pred_b_s<k>.npy`, `pooled/pred_rand_s<k>.npy` (1800 x 8 x 384 float32).
Estimate (추정): about 137 s per checkpoint (005 `feat`, Colab L4, notes/log.md 2026-11-09) -> about 5 min for two checkpoints plus model load; disk: 4 full files x 2.17 GB = 8.7 GB on the Colab disk (only the pooled files, about 44 MB, are copied to Drive unless COPY_FULL_FEATURES = True).
No training. No analysis. **Nothing is interpreted by this notebook.** Everything here is UNVERIFIED on Colab (written and checked on a CPU-only machine).

Outputs (Drive): `MyDrive/exp016_work/cache016/{meta/, pooled/, extract_s*.json[, feat_pred_out6*_s*.npy]}`, `logs/`, `timing_*.json`, `code_version.json`. Copy `cache016/` to `~/mylab_cache/exp016/` on the analysis machine (README).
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
sh('free -g | head -2')
'''))

C.append(code(r'''
# A2. SETTINGS (all Drive paths and options live here). Mount Drive first, then check that the paths below are right for YOUR Drive.
import os
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive'
WORK002 = os.environ.get('EXP002_WORK_ROOT', DRIVE + '/exp002_work')     # READ-ONLY: train_runs/outputs/exp002_multi_60_ind_160_s{1,2}/ (checkpoints), exp002_cache/q1_tokens/
WORK016 = os.environ.get('EXP016_WORK_ROOT', DRIVE + '/exp016_work')     # OUTPUT (persistent): cache016/, results/, logs/, timing_*.json
DATA_SRC = os.environ.get('EXP002_DRIVE_MOUNT_SRC', DRIVE + '/dino-wm-videos/[data]/[cloth-sim] cloth_move')   # same as the 004/009/015 notebooks; only <split>/metadata.pt is read from here (cell A6b)
REPO_URL = 'https://github.com/jongmin-s-multicore/probing-experiment.git'     # PUBLIC repository (cloned in A3)
REPO_REF = 'master'            # branch name OR commit hash (or tag); use a commit hash for an exactly reproducible run
GITHUB_TOKEN = None            # optional; not needed for the public repo
LOCAL_ROOT = '/content/cache016'                                         # extraction output on the Colab local disk (8.7 GB with full features)
COPY_FULL_FEATURES = False     # True: also copy the 4 full (1800,8,196,384) fp16 files (8.7 GB) to Drive; False: only meta/, pooled/, extract_s*.json
os.makedirs(WORK016, exist_ok=True)
for k, v in (('WORK002', WORK002), ('WORK016', WORK016)):
    print('%-9s = %s  exists=%s' % (k, v, os.path.exists(v)))
for ts in (1, 2):
    p = '%s/train_runs/outputs/exp002_multi_60_ind_160_s%d/checkpoints/model_latest.pth' % (WORK002, ts)
    print('checkpoint (b) seed %d: %s exists=%s' % (ts, p, os.path.exists(p)))
'''))

C.append(code(r'''
# A3. Code: git clone of the PUBLIC repo REPO_URL, checked out at REPO_REF (settings in cell A2). No embedded snapshot.
EXPECTED_CFG002_SHA = '@@CFG002SHA@@'    # 002/results.json config_sha256 read at notebook build time (@@STAMP@@)
import json, os, subprocess
REPO = '/content/mylab016'
EXPS = REPO + '/experiments'
EXP002, EXP004, EXP005, EXP016 = EXPS + '/002_single_size_sweep', EXPS + '/004_depth_truncation', EXPS + '/005_inductive_bias_probe', EXPS + '/016_size_static_history'
def git(*a, check=True):
    r = subprocess.run(['git', '-C', REPO] + list(a), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError('git %s failed: %s' % (' '.join(a[:2]), r.stderr.replace(GITHUB_TOKEN or '@@none@@', '***')))
    return r.stdout.strip()
clone_url = REPO_URL
if GITHUB_TOKEN:
    clone_url = REPO_URL.replace('https://', 'https://%s@' % GITHUB_TOKEN)
if not os.path.isdir(REPO + '/.git'):
    r = subprocess.run(['git', 'clone', clone_url, REPO], capture_output=True, text=True)
    assert r.returncode == 0, 'clone failed: ' + r.stderr.replace(GITHUB_TOKEN or '@@none@@', '***')
else:
    git('remote', 'set-url', 'origin', clone_url)
    git('fetch', '--tags', '--force', 'origin', '+refs/heads/*:refs/remotes/origin/*')
git('remote', 'set-url', 'origin', REPO_URL)          # do not keep the token in .git/config
if subprocess.run(['git', '-C', REPO, 'rev-parse', '--verify', '-q', 'origin/' + REPO_REF + '^{commit}'], capture_output=True).returncode == 0:
    target = 'origin/' + REPO_REF
else:
    target = REPO_REF
git('checkout', '--force', '--detach', target)
HEAD_SHA = git('rev-parse', 'HEAD')
CODE_VERSION = {'repo_url': REPO_URL, 'requested_ref': REPO_REF, 'git_head': HEAD_SHA, 'head_subject': git('log', '-1', '--format=%s'), 'head_date': git('log', '-1', '--format=%cI')}
print('code at HEAD', HEAD_SHA, '(ref %s)' % REPO_REF)
print(git('log', '--oneline', '-1'))
os.makedirs(WORK016, exist_ok=True)
json.dump(CODE_VERSION, open(WORK016 + '/code_version.json', 'w'), indent=1)
for p in (EXP002 + '/run.py', EXP002 + '/config.yaml', EXP004 + '/src/exp004/deep.py', EXP004 + '/config.yaml', EXP005 + '/src/exp005/feats.py', EXP005 + '/src/exp005/branch.py', EXP005 + '/src/exp005/base.py',
          EXP016 + '/run.py', EXP016 + '/config.yaml', EXP016 + '/src/exp016/stages.py', EXP016 + '/src/exp016/lib.py', EXP016 + '/src/exp016/data.py', EXP016 + '/src/exp016/base.py',
          EXP004 + '/colab/exp045_tools.py', EXP002 + '/colab/requirements_colab.txt', EXP004 + '/colab/requirements_colab_extra.txt'):
    assert os.path.isfile(p), 'missing in this ref: ' + p + ' (commit and push the code, or fix REPO_REF)'
import sys
sys.path.insert(0, EXP004 + '/colab')
import importlib, exp045_tools as T
importlib.reload(T)
print('exp045_tools loaded from', T.__file__)
'''))

C.append(code(r'''
# A4. Python environment: uv venv (3.9) with the 002 pins (+ matplotlib). Colab has no conda: documented exception to CLAUDE.md (same as 002/003/004/009/015).
USE_SYSTEM_PYTHON = False
VENV = '/content/venv016'
import hashlib, os, sys
REQ = [EXP002 + '/colab/requirements_colab.txt', EXP004 + '/colab/requirements_colab_extra.txt']
if USE_SYSTEM_PYTHON:
    PY = sys.executable
else:
    PY = VENV + '/bin/python'
    MARK = VENV + '/.exp016_ok_' + hashlib.sha256(b''.join(open(r, 'rb').read() for r in REQ)).hexdigest()[:12]
    if not os.path.exists(MARK):
        assert sh('pip install -q uv') == 0
        if not os.path.exists(PY):
            assert sh('uv venv --python 3.9 %s' % VENV) == 0
        assert sh('uv pip install --python %s --index-strategy unsafe-best-match -r %s -r %s' % (PY, REQ[0], REQ[1])) == 0
        open(MARK, 'w').write('ok\n')
CHK = "import sys,pkg_resources,torch,numpy,cv2,decord,hydra,yaml;print(sys.version.split()[0],'torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.is_available(),'numpy',numpy.__version__)"
assert sh('%s -c "%s"' % (PY, CHK)) == 0, 'environment check failed'
'''))

C.append(code(r'''
# A5. ACWM-Phys checkout at the pinned commit (== 002 config.yaml code.commit). Needed to unpickle the 002 checkpoints. NO resume patch (nothing is trained).
import re, subprocess, os
cfg002_txt = open(EXP002 + '/config.yaml').read()
COMMIT = re.search(r'commit:\s*"([0-9a-f]{40})"', cfg002_txt).group(1)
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
# A6. Environment variables, Drive-backed results/logs, stage helper.
import os, json, shutil
os.makedirs(LOCAL_ROOT, exist_ok=True)
base_env = dict(os.environ)
base_env.update({
    'DINO_WORK': '/content/dinowm', 'DATASET_DIR': '/content/dinowm/data',
    'DINO_TRAIN': WORK002 + '/train_runs',                                          # READ-ONLY use: checkpoints (<DINO_TRAIN>/outputs/exp002_multi_60_ind_160_s<seed>/)
    'EXP002_CACHE': WORK002 + '/exp002_cache',                                      # READ-ONLY use: q1_tokens
    'EXP016_CACHE': LOCAL_ROOT,                                                     # extraction output (meta/, pooled/, feat_pred_out6*_s*.npy)
    'ACWM_PHYS_SRC': SRC, 'WANDB_MODE': 'disabled', 'HYDRA_FULL_ERROR': '1', 'PYTHONUNBUFFERED': '1',
    'MPLBACKEND': 'Agg',
    'PATH': os.path.dirname(PY) + os.pathsep + os.environ['PATH'],
})
if not USE_SYSTEM_PYTHON:
    base_env['VIRTUAL_ENV'] = VENV
print(json.dumps({k: base_env[k] for k in ('DINO_TRAIN', 'EXP002_CACHE', 'EXP016_CACHE', 'ACWM_PHYS_SRC')}, indent=1))
print('016:', T.link_dirs(WORK016, EXP016, ('results', 'logs')))

def run016(stage, extra=(), dry=False):
    args = list(extra) + (['--dry-run'] if dry else [])
    rec = T.run_stage(PY, EXP016, stage, args, base_env, timing_file=None if dry else WORK016 + '/timing_main.json', label='016:%s%s' % (stage, '(dry)' if dry else ''))
    if rec['rc'] == 4 and not dry:
        raise SystemExit('PREFLIGHT FAILED (exit code 4, NO attempt consumed). Nothing was computed. Read the "PREFLIGHT ERROR" line above / log %s, fix the input, then run this cell again.' % rec['log'])
    T.require_ok(rec, EXP016 + '/results')
    return rec
'''))

C.append(code(r'''
# A6b. metadata.pt of the training manifests of the (b) runs seeds 1, 2 (needed by exp002 model_io.action_stats_for_run -> ManifestDataset: action mean/std). Only metadata.pt files, no mp4.
import json, os, shutil, tarfile
from pathlib import Path
need = {}
for ts in (1, 2):
    mp = Path(WORK002) / 'train_runs' / 'outputs' / ('exp002_multi_60_ind_160_s%d' % ts) / 'train_manifest.json'
    assert mp.exists(), 'missing ' + str(mp)
    for ep in json.load(open(mp))['episodes']:
        need.setdefault(ep['dir'], set()).add('multi_60_ind_160_s%d' % ts)
print('episode dirs in the manifests:', {d: sorted(v) for d, v in need.items()})
def safe_member(name):
    return not name.startswith('/') and '..' not in name.split('/')
missing = []
tar_path = Path(WORK002) / 'cloth_sim_data.tar'
tf = None
for d in sorted(need):
    dest = Path(d) / 'metadata.pt'
    split = Path(d).name
    if dest.exists():
        print('local ok   ', dest); continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    got = None
    for cand in (Path(DATA_SRC) / split / 'metadata.pt', Path(DATA_SRC) / 'cloth_sim' / split / 'metadata.pt'):
        if cand.exists():
            shutil.copyfile(cand, dest); got = 'copied from ' + str(cand); break
    if got is None and tar_path.exists():
        if tf is None:
            tf = tarfile.open(tar_path, 'r:*')
        for m in tf:
            if not safe_member(m.name) or not m.isfile():
                continue
            parts = m.name.split('/')
            if parts[-1] == 'metadata.pt' and len(parts) >= 2 and parts[-2] == split:
                with tf.extractfile(m) as fi, open(dest, 'wb') as fo:
                    shutil.copyfileobj(fi, fo)
                got = 'extracted %s from %s' % (m.name, tar_path); break
    if got is None:
        missing.append(d); print('!! NOT FOUND', dest)
    else:
        print(got, '->', dest)
if tf is not None:
    tf.close()
if missing:
    raise SystemExit('metadata.pt not found for splits %s. Fix DATA_SRC in cell A2 or put cloth_sim_data.tar into %s. Nothing was run.' % ([Path(d).name for d in missing], WORK002))
print('metadata.pt present for all %d episode dirs' % len(need))
'''))

C.append(code(r'''
# A7. Disk. Estimate (추정): extract writes 4 full files of 2.17 GB (8.7 GB) + pooled 44 MB; export_meta writes about 25 MB.
T.disk_report(['/content', WORK016], need_gb={'016 full features (local) + meta + pooled': 10})
free_local = shutil.disk_usage('/content').free / 1e9
print('free local disk: %.0f GB' % free_local, ('  !! LOW (< 12 GB): the 4 full feature files (8.7 GB) may not fit; free space or ask the human to change extract.keep_full_features in config.yaml' if free_local < 12 else ''))
'''))

C.append(md(r'''
# B. Check (read-only; nothing is trained)
'''))

C.append(code(r'''
# B1. Inputs on Drive: 002 (b) checkpoints of seeds 1, 2 (DONE, final checkpoint), Q1 cache, 002 config fingerprint. Stops with a clear message if something is missing. Writes nothing.
ok, bad, lines = T.check_inputs(WORK002, [1, 2], suffixes=('',), expected_epoch=15, expected_cfg_sha=EXPECTED_CFG002_SHA, cfg002_path=EXP002 + '/config.yaml', need_manifest=False)
print('\n'.join(lines))
if not ok:
    raise SystemExit('INPUTS MISSING - stopping (nothing was run):\n  - ' + '\n  - '.join(bad) + '\n  Fix the paths in cell A2 (WORK002).')
print('inputs OK')
'''))

C.append(code(r'''
# B2. Dry runs (plan only; no GPU work, no attempt recorded). `run.py check` is NOT run here: it checks the local analysis caches (004 / 005 files) that do not exist on Colab.
run016('export_meta', dry=True)
run016('extract', dry=True)
print(T.read_yaml_values(EXP016 + '/config.yaml', ['pilot', 'seed', 'extract.train_seeds', 'representations.random_init_seed_base', 'extract.batch_episodes']))
'''))

C.append(md(r'''
# C. Selftest (CPU, synthetic data; expected: failed=0; about a minute)
'''))

C.append(code(r'''
# C1. selftest (does not touch Drive inputs)
rec = run016('selftest')
print('selftest %.0f s, log %s' % (rec['seconds'], rec['log']))
'''))

C.append(md(r'''
# D. Approval
'''))

C.append(code(r'''
# D0. APPROVAL (CLAUDE.md: GPU runs need a human). The user approved this small extraction on 2026-11-18 (hypotheses.md 016 Confirmation record); this flag still has to be set by the human in the notebook.
APPROVED_EXTRACT_016 = False
print('APPROVED_EXTRACT_016 =', APPROVED_EXTRACT_016)
'''))

C.append(md(r'''
# E. `export_meta` (CPU only; reads the 002 Q1 cache on Drive, about 3.5 GB of frames; a few minutes, 추정)
'''))

C.append(code(r'''
# E1. mask_feat (E,13,3), actions_raw (E,60,6), pixel16 (E,8,16,16,3), rows.json, meta.json -> LOCAL_ROOT/meta. No GPU, no model, no approval flag needed. Refuses if the Q1 cache rows differ from the layout derived from config.
rec = run016('export_meta')
print('export_meta %.0f s' % rec['seconds'])
print(sorted(os.listdir(LOCAL_ROOT + '/meta')))
'''))

C.append(md(r'''
# F. `extract` (GPU; needs `APPROVED_EXTRACT_016 = True`)
'''))

C.append(code(r'''
# F1. extract train seeds 1 and 2: real + random-init predictor, pred_out6, 1800 episodes x 8 frames, then pooled files. Finished seeds (extract_s<k>.json) are skipped.
if not APPROVED_EXTRACT_016:
    print('사람 승인 필요(CLAUDE.md): APPROVED_EXTRACT_016 = False -> nothing was run.')
else:
    v = T.read_yaml_values(EXP016 + '/config.yaml', ['pilot', 'seed', 'extract.train_seeds', 'extract.keep_full_features'])
    print('016 config:', v)
    rec = run016('extract')
    print('>>> extract done in %.0f s (sampled peak GPU %s MiB), log %s' % (rec['seconds'], rec['vram_peak_sampled_mib'], rec['log']))
    for ts in (1, 2):
        p = '%s/extract_s%d.json' % (LOCAL_ROOT, ts)
        if os.path.exists(p):
            m = json.load(open(p))
            print('seed %d: blocks %s num_hist %s first-batch encoder-vs-cache max diff %.3g seconds %s pooled %s' % (ts, m['n_predictor_blocks'], m['num_hist'], m['first_batch_max_abs_diff_encoder_vs_cache'], m['seconds'], {k: v['shape'] for k, v in m['pooled'].items()}))
'''))

C.append(md(r'''
# G. Copy to Drive (persistent) and download instructions
'''))

C.append(code(r'''
# G1. Copy meta/, pooled/, extract_s*.json (and optionally the full files) from the local disk to Drive. Idempotent.
import glob
OUT = WORK016 + '/cache016'
os.makedirs(OUT, exist_ok=True)
for name in ('meta', 'pooled'):
    if os.path.isdir(LOCAL_ROOT + '/' + name):
        shutil.copytree(LOCAL_ROOT + '/' + name, OUT + '/' + name, dirs_exist_ok=True)
for f in glob.glob(LOCAL_ROOT + '/extract_s*.json'):
    shutil.copy2(f, OUT)
if COPY_FULL_FEATURES:
    for f in glob.glob(LOCAL_ROOT + '/feat_pred_out6*_s*.npy'):
        shutil.copy2(f, OUT)
for f in sorted(glob.glob(OUT + '/**/*', recursive=True)):
    if os.path.isfile(f):
        print(f, os.path.getsize(f))
print('Next (on the analysis machine): copy %s to ~/mylab_cache/exp016/ (or set EXP016_CACHE), then `python run.py check` in experiments/016_size_static_history.' % OUT)
'''))

C.append(code(r'''
# G2. Flush Drive writes before leaving.
from google.colab import drive
drive.flush_and_unmount()
'''))


def main():
    expected = json.loads((EXPS / "002_single_size_sweep" / "results.json").read_text())["config_sha256"]
    stamp = time.strftime("%F %T")
    for c in C:
        if c["cell_type"] == "code":
            c["source"] = [s.replace("@@STAMP@@", stamp).replace("@@CFG002SHA@@", expected) for s in c["source"]]
            if any("@@" in s and ("CFG002SHA" in s or "STAMP" in s) for s in c["source"]):
                raise SystemExit("placeholder left")
    nb = {"cells": C, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    out = HERE / "exp016_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("wrote", out, "cells", len(C))


if __name__ == "__main__":
    main()
