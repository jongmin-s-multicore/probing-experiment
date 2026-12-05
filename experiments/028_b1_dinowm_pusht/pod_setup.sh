#!/usr/bin/env bash
# Bootstrap of a FRESH RunPod pod for experiments 028 (and 024 / 031-037: same Push-T inputs). Run from the repository
# root on the pod:   bash experiments/028_b1_dinowm_pusht/pod_setup.sh [--dry-run] [--skip-env] [--skip-cache]
#
# Steps (each: up to 3 attempts, CLAUDE.md retry limit; each logs wall-clock seconds and disk use; a finished step has a
# marker in $DINO_WORK/.pod_setup/ and is skipped on the next run, so the script is idempotent):
#   preflight   disk, GPU, tools                       apt   missing system packages (root only)
#   env         thread0/repro/setup/install_env.sh: micromamba env (Python 3.9, pinned), MuJoCo 2.1, mujoco-py.
#               tar runs with --no-same-owner (TAR_OPTIONS + a tar wrapper first on PATH): as root, tar restores the
#               archive owner and failed on the mujoco tarball on the 024 pod
#   download    pusht_noise.zip (2.8 GB) and outputs.zip (0.95 GB, released checkpoints) from the authors' OSF project
#               (thread0/README.md): URLs, sizes, OSF md5 and local sha256 -> $DINO_WORK/pod_setup/osf_files.json
#   unpack      $DATASET_DIR/pusht_noise, $DINO_CKPT/outputs/pusht (unzip; the zips are kept)
#   verify      torch + CUDA, mujoco_py, DINOv2 from torch.hub (warms $TORCH_HOME), the unpacked files
#   cache       python -m lehami.frame_cache (decoded-frame cache $DINO_WORK/frame_cache/pusht_noise) + --verify
#   envfile     $DINO_WORK/pod_env.sh (DATASET_DIR, DINO_CKPT, DINO_WORK, DINO_ENV, TORCH_HOME ...), sourced from ~/.bashrc
# Environment (defaults for a RunPod pod with /workspace): DINO_WORK=/workspace/dinowm (all work files), override before running.
# Exit codes: 0 done, 1 preflight, 3 env, 4 download, 5 unpack, 6 verify, 7 cache, 2 bad arguments.
# Nothing here touches the GPU beyond a 512x512 matmul and the DINOv2 load; no experiment is run.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ROOT=$(pwd)
DRY=0; SKIP_ENV=0; SKIP_CACHE=0
for a in "$@"; do case $a in --dry-run) DRY=1 ;; --skip-env) SKIP_ENV=1 ;; --skip-cache) SKIP_CACHE=1 ;; *) echo "usage: $0 [--dry-run] [--skip-env] [--skip-cache]"; exit 2 ;; esac; done

export DINO_WORK=${DINO_WORK:-/workspace/dinowm}
mkdir -p "$DINO_WORK/.pod_setup" "$DINO_WORK/pod_setup" "$DINO_WORK/tools/shim" || exit 1
LOG="$DINO_WORK/pod_setup/pod_setup.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
disk() { df -h "$DINO_WORK" | tail -1 | awk '{print "disk " $3 " used / " $2 ", " $4 " free (" $5 ")"}'; }

# tar without ownership restore (GNU tar honours TAR_OPTIONS; the wrapper covers a tar that does not)
REAL_TAR=$(command -v tar || true)
if [ -n "$REAL_TAR" ] && [ ! -e "$DINO_WORK/tools/shim/tar" ]; then
  printf '#!/bin/sh\nexec %s --no-same-owner "$@"\n' "$REAL_TAR" > "$DINO_WORK/tools/shim/tar"; chmod +x "$DINO_WORK/tools/shim/tar"
fi
export TAR_OPTIONS="--no-same-owner"
export PATH="$DINO_WORK/tools/shim:$PATH"

# shellcheck disable=SC1091
source thread0/repro/env.sh || { say "cannot source thread0/repro/env.sh"; exit 1; }
export DINO_WORK DATASET_DIR DINO_CKPT DINO_ENV TORCH_HOME

step() {  # name exitcode function
  local name=$1 code=$2 fn=$3 n t0 rc
  if [ -f "$DINO_WORK/.pod_setup/$name.done" ]; then say "step $name: already done ($(cat "$DINO_WORK/.pod_setup/$name.done")), skipped"; return 0; fi
  for n in 1 2 3; do
    say "step $name attempt $n/3 start; $(disk)"
    t0=$(date +%s)
    if [ $DRY == 1 ]; then say "dry run: would call $fn"; return 0; fi
    $fn; rc=$?
    say "step $name attempt $n: exit $rc, $(( $(date +%s) - t0 )) s; $(disk)"
    if [ $rc == 0 ]; then echo "$(date '+%F %T') $(( $(date +%s) - t0 )) s" > "$DINO_WORK/.pod_setup/$name.done"; return 0; fi
  done
  say "STOP: step $name failed 3 times (exit code $code)"; exit "$code"
}

do_preflight() {
  say "host $(hostname), user $(id -un), DINO_WORK=$DINO_WORK DATASET_DIR=$DATASET_DIR DINO_CKPT=$DINO_CKPT DINO_ENV=$DINO_ENV"
  for t in git curl unzip bzip2 gcc python3; do command -v $t >/dev/null 2>&1 || say "WARNING tool missing: $t"; done
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -2 | tee -a "$LOG"
  local free_gb; free_gb=$(df -BG "$DINO_WORK" | tail -1 | awk '{gsub("G","",$4); print $4}')
  say "free disk ${free_gb} GB (need about 9 GB env + 4 GB pip + 4 GB zips + 7 GB data + frame cache)"
  [ "${free_gb:-0}" -ge 40 ] || { say "less than 40 GB free"; return 1; }
}

do_apt() {
  if [ "$(id -u)" != 0 ] || ! command -v apt-get >/dev/null 2>&1; then say "not root or no apt-get: skipping system packages"; return 0; fi
  local need=""
  for p in git curl bzip2 unzip zip gcc libglew-dev libgl1-mesa-dev patchelf; do dpkg -s $p >/dev/null 2>&1 || need="$need $p"; done
  [ -z "$need" ] && { say "system packages present"; return 0; }
  say "apt-get install$need"; apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $need
}

do_env() {
  if [ -x "$DINO_ENV/bin/python" ] && [ -d "$MUJOCO_DIR/bin" ] && "$DINO_ENV/bin/python" -c "import mujoco_py" >/dev/null 2>&1; then
    say "env already usable ($DINO_ENV)"; return 0
  fi
  bash thread0/repro/setup/install_env.sh 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"
}

do_download() {
  python3 experiments/028_b1_dinowm_pusht/pod_fetch.py "$DINO_DOWNLOADS" "$DINO_WORK/pod_setup/osf_files.json" 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}

do_unpack() {
  mkdir -p "$DATASET_DIR" "$DINO_CKPT"
  if [ ! -f "$DATASET_DIR/pusht_noise/train/states.pth" ]; then
    unzip -q -o "$DINO_DOWNLOADS/pusht_noise.zip" -d "$DATASET_DIR" -x '__MACOSX/*' || return 1
  fi
  if [ ! -f "$DINO_CKPT/outputs/pusht/hydra.yaml" ]; then
    unzip -q -o "$DINO_DOWNLOADS/outputs.zip" 'outputs/pusht/*' -d "$DINO_CKPT" -x '__MACOSX/*' || return 1
  fi
  du -sh "$DATASET_DIR/pusht_noise" "$DINO_CKPT/outputs/pusht" 2>&1 | tee -a "$LOG"
  [ -f "$DATASET_DIR/pusht_noise/train/states.pth" ] && [ -f "$DINO_CKPT/outputs/pusht/hydra.yaml" ] \
    && ls "$DINO_CKPT"/outputs/pusht/checkpoints/ | head -3 | tee -a "$LOG"
}

do_verify() {
  python - <<'PY' 2>&1 | grep -v -i warn | tee -a "$LOG"
import sys, torch
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
assert torch.cuda.is_available(), "no CUDA"
a = torch.randn(512, 512, device="cuda"); print("matmul", float((a @ a).abs().mean()))
import mujoco_py; print("mujoco_py", mujoco_py.__version__)
sys.path.insert(0, "thread0")
from models.dino import DinoV2Encoder
m = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens").cuda().eval()
with torch.no_grad(): print("dinov2 patch tokens", tuple(m(torch.randn(1, 3, 196, 196).cuda()).shape))
PY
  [ "${PIPESTATUS[0]}" == 0 ] || return 1
  for f in "$DATASET_DIR/pusht_noise/train/states.pth" "$DATASET_DIR/pusht_noise/val/states.pth" "$DINO_CKPT/outputs/pusht/hydra.yaml"; do
    [ -f "$f" ] || { say "missing $f"; return 1; }
  done
  ls "$DINO_CKPT"/outputs/pusht/checkpoints/model_latest.pth >/dev/null 2>&1 || say "WARNING: no model_latest.pth in the released checkpoint dir ($(ls "$DINO_CKPT"/outputs/pusht/checkpoints 2>&1 | head -3 | tr '\n' ' '))"
}

do_cache() {
  python -m lehami.frame_cache --config experiments/028_b1_dinowm_pusht/config.yaml --dataset pusht 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" == 0 ] || return 1
  python -m lehami.frame_cache --config experiments/028_b1_dinowm_pusht/config.yaml --dataset pusht --verify 50 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}

do_envfile() {
  cat > "$DINO_WORK/pod_env.sh" <<ENVF
# written by experiments/028_b1_dinowm_pusht/pod_setup.sh on $(date '+%F %T')
export DINO_WORK=$DINO_WORK
source $ROOT/thread0/repro/env.sh   # DATASET_DIR=\$DINO_WORK/data, DINO_CKPT=\$DINO_WORK/checkpoints, DINO_ENV, TORCH_HOME, PATH
export DATASET_DIR=$DATASET_DIR DINO_CKPT=$DINO_CKPT
ENVF
  grep -q "$DINO_WORK/pod_env.sh" ~/.bashrc 2>/dev/null || echo "source $DINO_WORK/pod_env.sh" >> ~/.bashrc
  say "wrote $DINO_WORK/pod_env.sh (DATASET_DIR=$DATASET_DIR DINO_CKPT=$DINO_CKPT DINO_WORK=$DINO_WORK)"
}

step preflight 1 do_preflight
step apt 1 do_apt
[ $SKIP_ENV == 1 ] || step env 3 do_env
step download 4 do_download
step unpack 5 do_unpack
step verify 6 do_verify
[ $SKIP_CACHE == 1 ] || step cache 7 do_cache
step envfile 1 do_envfile
say "DONE. Next: source $DINO_WORK/pod_env.sh; python experiments/028_b1_dinowm_pusht/run.py --check; then --smoke --gpu 0 (after approval)"
exit 0
