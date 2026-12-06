#!/usr/bin/env bash
# THIS pod (4x A100 SXM 80 GB, US-MD-1, repo /workspace/mylab, 128 visible cores but a CPU quota of ~54; other jobs may be using the
# GPUs). Run from anywhere:
#   bash /workspace/mylab/experiments/026_lehami_cloth_size/pod_026.sh
# (the older L40S layout, repo /root/exp024/mylab, still works if DINO_WORK etc. are exported before the call.)
#
# Steps (each retried up to 3 times, CLAUDE.md retry limit; exit codes of every attempt go to pod_026.log):
#   1. download the data (mid4 train splits, ind_train metadata for the action statistics, all 9 test splits) and the three
#      DINO-WM mid4 checkpoints (epoch 15) from Google Drive with rclone;                         [no GPU]
#   2. thread0 branch hanbin5/ood-pull as a separate git worktree $DINO_WORK/ood_pull_src (DINOWM_SRC; thread0's checked-out commit
#      is not changed): the model code that the DINO-WM checkpoints need;                         [no GPU]
#   3. (WAIT_FOR_025=1 only) wait until experiment 025 is not running; default 0 here (025 does not run on this pod);
#   4. build the frame cache (lehami.cloth_cache) and verify it;                                  [no GPU, CPU decode]
#   5. --check;                                                                                   [no GPU]
#   6. --smoke (needs one free GPU; honours CUDA_VISIBLE_DEVICES).
# The script STOPS after the smoke. It never starts the main run: schedule the per-seed training yourself (README, "Run on the A100 pod").
#
# Environment overrides:
#   POD_ENV=/workspace/dinowm/pod_env.sh   sourced first when it exists (DATASET_DIR, DINO_TRAIN, DINO_WORK, DINO_ENV)
#   STOP_AFTER=smoke|check|cache|ckpts     stop (exit 0) after that step; "cache" = data + checkpoints + worktree + cache, no GPU needed
#   EXP026_CACHE_WORKERS=8                 decode processes of the frame cache (spawn pool; other jobs use the CPUs)
#   CLOTH_NUM_WORKERS=12                   DataLoader workers of a training process (overrides train.num_workers=12; keep <= 16); not used by this script
#   EXP026_SMOKE_WORKERS=4                 the same for the smoke (the config's smoke value)
#   EXP026_DRIVE_REMOTES="gdrive gdrive_rw"  rclone remotes tried in this order (the pod has gdrive_rw)
# Exit codes: 0 done (or STOP_AFTER reached), 1 environment, 3 download failed, 4 ood-pull code, 5 cache failed, 10 check failed,
# 11 smoke failed (after 3 attempts).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ROOT=$(pwd)
EXP=experiments/026_lehami_cloth_size
LOG="$EXP/pod_026.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

POD_ENV=${POD_ENV:-/workspace/dinowm/pod_env.sh}
# shellcheck disable=SC1090
[ -f "$POD_ENV" ] && source "$POD_ENV"
export DINO_WORK=${DINO_WORK:-/workspace/dinowm}
export DINO_ENV=${DINO_ENV:-/workspace/dinowm/envs/dino_wm}
# shellcheck disable=SC1091
source thread0/repro/env.sh || { say "cannot source thread0/repro/env.sh"; exit 1; }
[ -n "${DINOWM_SRC:-}" ] || export DINOWM_SRC="$DINO_WORK/ood_pull_src"   # an empty DINOWM_SRC (pod_env.sh) counts as unset
CACHE_WORKERS=${EXP026_CACHE_WORKERS:-8}
STOP_AFTER=${STOP_AFTER:-smoke}
# the env python first (hydra, decord, ...); a conda-style env has bin/python
[ -x "$DINO_ENV/bin/python" ] && export PATH="$DINO_ENV/bin:$PATH"
stop_if() { if [ "$STOP_AFTER" = "$1" ]; then say "STOP_AFTER=$1 reached"; exit 0; fi; }

DRIVE_DATA='[data]/[cloth-sim] cloth_move'
DRIVE_DATA_ROOT="dino-wm-videos/$DRIVE_DATA"
DRIVE_CKPT_ROOT='model_weights/dino-wm-cloth-size/outputs'
CLOTH="$DATASET_DIR/cloth_sim"
LEVELS="a026 a040 a060 a080 ind a125 a160 a200 a248"
TRAIN_LEVELS="a060 a080 a125 a160"

retry() {  # name, command...  (3 attempts)
  local name=$1; shift
  local n
  for n in 1 2 3; do
    say "$name attempt $n/3: $*"
    "$@"; local code=$?
    say "$name attempt $n exit code $code"
    if [ "$code" -eq 0 ]; then return 0; fi
  done
  return 1
}

pick_remote() {  # a path that must exist on the remote -> prints the first rclone remote that lists it
  local path=$1 r
  for r in ${EXP026_DRIVE_REMOTES:-gdrive gdrive_rw}; do
    if rclone lsf "$r:$path" --max-depth 1 >/dev/null 2>&1; then echo "$r"; return 0; fi
  done
  return 1
}

download_data() {
  local r split
  r=$(pick_remote "$DRIVE_DATA_ROOT") || { say "no rclone remote lists $DRIVE_DATA_ROOT"; return 1; }
  say "data remote: $r"
  mkdir -p "$CLOTH"
  for split in $LEVELS; do
    rclone copy "$r:$DRIVE_DATA_ROOT/${split}_test" "$CLOTH/${split}_test" --transfers 8 --checkers 8 || return 1
  done
  for split in $TRAIN_LEVELS; do
    rclone copy "$r:$DRIVE_DATA_ROOT/${split}_train" "$CLOTH/${split}_train" --transfers 8 --checkers 8 || return 1
  done
  # action statistics: the metadata of the whole ind_train split (no videos)
  rclone copy "$r:$DRIVE_DATA_ROOT/ind_train" "$CLOTH/ind_train" --include metadata.pt || return 1
  local n bad=0
  for split in $LEVELS; do
    n=$(ls "$CLOTH/${split}_test" 2>/dev/null | grep -c '\.mp4$')
    [ "$n" -eq 100 ] || { say "${split}_test has $n mp4 files, expected 100"; bad=1; }
  done
  for split in $TRAIN_LEVELS; do
    n=$(ls "$CLOTH/${split}_train" 2>/dev/null | grep -c '\.mp4$')
    [ "$n" -eq 2000 ] || { say "${split}_train has $n mp4 files, expected 2000"; bad=1; }
  done
  [ -f "$CLOTH/ind_train/metadata.pt" ] || { say "ind_train/metadata.pt missing"; bad=1; }
  [ "$bad" -eq 0 ]
}

download_ckpts() {
  local r seed run
  r=$(pick_remote "$DRIVE_CKPT_ROOT") || { say "no rclone remote lists $DRIVE_CKPT_ROOT"; return 1; }
  say "checkpoint remote: $r"
  for seed in 0 1 2; do
    run="train_cloth_sim_h1f5_mid4_s$seed"
    mkdir -p "$DINO_TRAIN/outputs/$run/checkpoints"
    rclone copy "$r:$DRIVE_CKPT_ROOT/$run" "$DINO_TRAIN/outputs/$run" --include hydra.yaml --include checkpoints/model_15.pth || return 1
    [ -f "$DINO_TRAIN/outputs/$run/checkpoints/model_15.pth" ] && [ -f "$DINO_TRAIN/outputs/$run/hydra.yaml" ] || { say "$run incomplete"; return 1; }
  done
}

ood_pull_code() {
  if [ -f "$DINOWM_SRC/models/visual_world_model.py" ]; then return 0; fi
  if git -C thread0 fetch upstream 'refs/heads/hanbin5/ood-pull:refs/remotes/upstream/hanbin5/ood-pull' \
     && git -C thread0 worktree add --detach "$DINOWM_SRC" upstream/hanbin5/ood-pull; then return 0; fi
  rm -rf "$DINOWM_SRC"
  git clone --depth 1 --branch hanbin5/ood-pull https://github.com/jongmin-s-multicore/thread0.git "$DINOWM_SRC" || return 1
  [ -f "$DINOWM_SRC/models/visual_world_model.py" ]
}

build_cache() {
  python -m lehami.cloth_cache --config "$EXP/config.yaml" --workers "$CACHE_WORKERS" || return 1
  python -m lehami.cloth_cache --config "$EXP/config.yaml" --verify 20
}

attempt_run() {  # name, args...
  local name=$1; shift
  retry "$name" python "$EXP/run.py" "$@"
}

say "start: repo $ROOT, DINO_WORK $DINO_WORK, DATASET_DIR $DATASET_DIR, DINO_TRAIN $DINO_TRAIN, DINOWM_SRC $DINOWM_SRC"
df -h "$DINO_WORK" 2>/dev/null | tail -1 | tee -a "$LOG"
command -v rclone >/dev/null || { say "rclone not installed"; exit 1; }
python -c "import torch, decord, hydra, omegaconf, einops, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tee -a "$LOG"

ensure_plot_pkgs() {
  python -c "import matplotlib, PIL" 2>/dev/null && return 0
  python -m pip install --quiet matplotlib pillow && python -c "import matplotlib, PIL"
}

retry download_data download_data || { say "STOP: data download failed 3 times"; exit 3; }
retry download_ckpts download_ckpts || { say "STOP: checkpoint download failed 3 times"; exit 3; }
retry ood_pull_code ood_pull_code || { say "STOP: could not get thread0 branch hanbin5/ood-pull"; exit 4; }
retry plot_packages ensure_plot_pkgs || { say "STOP: matplotlib / pillow (qualitative stage) are not importable and pip install failed"; exit 1; }
stop_if ckpts

if [ "${WAIT_FOR_025:-0}" = "1" ]; then
  while pgrep -f '025_lehami_alpha_sweep/(run\.py|pod_next\.sh)|lehami\.alpha_sweep' >/dev/null; do
    say "experiment 025 is still running; waiting 120 s"; sleep 120
  done
  say "experiment 025 is not running"
fi

retry build_cache build_cache || { say "STOP: frame cache build failed 3 times"; exit 5; }
stop_if cache
attempt_run check --check || { say "STOP: check failed 3 times"; exit 10; }
stop_if check
CLOTH_NUM_WORKERS=${EXP026_SMOKE_WORKERS:-4} attempt_run smoke --smoke || { say "STOP: smoke failed 3 times"; exit 11; }
say "smoke exit 0; stage seconds and the projected full training time are in $EXP/results_smoke.json (seeds.*.train.projected_full_train_seconds)"
say "STOPPED after the smoke on purpose: the main run is not started by this script. Per-seed training: README 'Run on the A100 pod'."
exit 0
