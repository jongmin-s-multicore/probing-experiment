#!/usr/bin/env bash
# Run on the RunPod pod (L40S, 125 GB RAM, ~249 GB free disk) from the repository root, e.g.
#   cd /root/exp024/mylab && bash experiments/026_lehami_cloth_size/pod_026.sh
# Pod facts: DINO_ENV=/workspace/dinowm/envs/dino_wm, DINO_WORK=/root/exp024/dinowm (exported below if you did not).
#
# Steps (each retried up to 3 times, CLAUDE.md retry limit; exit codes of every attempt go to pod_026.log):
#   1. download the data (mid4 train splits, ind_train metadata for the action statistics, all 9 test splits) and the three
#      DINO-WM mid4 checkpoints (epoch 15) from Google Drive with rclone;
#   2. thread0 branch hanbin5/ood-pull as a separate git worktree $DINO_WORK/ood_pull_src (DINOWM_SRC; thread0's checked-out commit
#      is not changed): the model code that the DINO-WM checkpoints need;
#   3. wait until experiment 025 is not running any more (WAIT_FOR_025=0 skips the wait);
#   4. build the frame cache (lehami/cloth_cache.py) and verify it;
#   5. --check, --smoke, and only if the smoke exited 0 the main run (config approved: true).
# Exit codes: 0 all done, 1 environment, 3 download failed, 4 ood-pull code, 5 cache failed, 10 check failed, 11 smoke failed,
# 12 main run failed (after 3 attempts).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ROOT=$(pwd)
EXP=experiments/026_lehami_cloth_size
LOG="$EXP/pod_026.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

export DINO_WORK=${DINO_WORK:-/root/exp024/dinowm}
export DINO_ENV=${DINO_ENV:-/workspace/dinowm/envs/dino_wm}
# shellcheck disable=SC1091
source thread0/repro/env.sh || { say "cannot source thread0/repro/env.sh"; exit 1; }
export DINOWM_SRC=${DINOWM_SRC:-$DINO_WORK/ood_pull_src}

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
  python -m lehami.cloth_cache --config "$EXP/config.yaml" || return 1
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

retry download_data download_data || { say "STOP: data download failed 3 times"; exit 3; }
retry download_ckpts download_ckpts || { say "STOP: checkpoint download failed 3 times"; exit 3; }
retry ood_pull_code ood_pull_code || { say "STOP: could not get thread0 branch hanbin5/ood-pull"; exit 4; }

if [ "${WAIT_FOR_025:-1}" = "1" ]; then
  while pgrep -f '025_lehami_alpha_sweep/(run\.py|pod_next\.sh)|lehami\.alpha_sweep' >/dev/null; do
    say "experiment 025 is still running; waiting 120 s"; sleep 120
  done
  say "experiment 025 is not running"
fi

retry build_cache build_cache || { say "STOP: frame cache build failed 3 times"; exit 5; }
attempt_run check --check || { say "STOP: check failed 3 times"; exit 10; }
attempt_run smoke --smoke || { say "STOP: smoke failed 3 times"; exit 11; }
say "smoke exit 0; stage seconds and the projected full training time are in $EXP/results_smoke.json (seeds.*.train.projected_full_train_seconds)"
attempt_run main || { say "STOP: main run failed 3 times (see $EXP/outputs/logs and results.json)"; exit 12; }
say "DONE: main run exit 0; results in $EXP/results.json, outputs uploaded by the runner"
exit 0
