#!/usr/bin/env bash
# Run on the pod after experiment 024 has finished, from /workspace/mylab (the repository root), in a shell that can
# `source thread0/repro/env.sh`:   bash experiments/025_lehami_alpha_sweep/pod_next.sh
#
# 1. stops cleanly (exit 3, nothing run) if 024's PushT main outputs are missing;
# 2. --check, --smoke, and (only if the smoke exited 0) the main run, each up to 3 attempts (CLAUDE.md retry limit).
# Exit codes of every attempt go to experiments/025_lehami_alpha_sweep/pod_next.log. The script's own exit code is
# 0 all done, 3 024 outputs missing, 10 check failed, 11 smoke failed, 12 main run failed (after 3 attempts).
# The main run needs `approved: true` in config.yaml (exit code 2 from run.py otherwise, logged like any failure).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ROOT=$(pwd)
EXP=experiments/025_lehami_alpha_sweep
LOG="$EXP/pod_next.log"
REF=experiments/024_lehami_pusht_rope/outputs/pusht
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# shellcheck disable=SC1091
source thread0/repro/env.sh || { say "cannot source thread0/repro/env.sh"; exit 1; }

missing=0
for f in "$REF/plan_pairs.pkl" "$REF/s0/train/best.pt" "$REF/s1/train/best.pt" "$REF/s2/train/best.pt" \
         "$REF/s0/plan.json" "$REF/s1/plan.json" "$REF/s2/plan.json"; do
  if [ ! -f "$f" ]; then say "024 output missing: $f"; missing=1; fi
done
if [ "$missing" -ne 0 ]; then say "STOP: 024 PushT main outputs are incomplete; nothing was run (exit 3)"; exit 3; fi

attempt_run() {  # name, args...
  local name=$1; shift
  local n code
  for n in 1 2 3; do
    say "$name attempt $n/3: python $EXP/run.py $*"
    python "$EXP/run.py" "$@"
    code=$?
    say "$name attempt $n exit code $code"
    if [ "$code" -eq 0 ]; then return 0; fi
  done
  return 1
}

attempt_run check --check || { say "STOP: check failed 3 times"; exit 10; }
attempt_run smoke --smoke || { say "STOP: smoke failed 3 times"; exit 11; }
attempt_run main || { say "STOP: main run failed 3 times (see $EXP/outputs/logs and results.json)"; exit 12; }
say "DONE: main run exit 0; results in $EXP/results.json, outputs uploaded by the runner"
exit 0
