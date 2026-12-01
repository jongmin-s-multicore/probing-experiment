#!/usr/bin/env bash
# Builds ONLY code023.tgz (no download, no Drive access, no Colab). Contents: experiments/023_phys_query (code, config, README/CHANGES; without logs, results, __pycache__)
# + experiments/002_single_size_sweep/{src,config.yaml,colab/requirements_colab.txt} + experiments/018_size_oracle_cond/src. All imported, never modified.
# The config.yaml inside the bundle must already have approved.gpu_smoke: true (a HUMAN sets it after approving the smoke run); the Colab driver refuses otherwise.
set -euo pipefail
OUT="${1:-$HOME/mylab_cache/exp023/code_bundle}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$(basename "$REPO")"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
PATHS="experiments/023_phys_query experiments/018_size_oracle_cond/src experiments/002_single_size_sweep/src experiments/002_single_size_sweep/config.yaml experiments/002_single_size_sweep/colab/requirements_colab.txt"
{
  echo "git_head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_dirty_bundled_paths: $(cd "$REPO" && git status --porcelain -- $PATHS 2>/dev/null | wc -l)"
  echo "built_utc: $(date -u +%FT%TZ)"
} > "$TMP/BUNDLE_INFO.txt"
E23="$R/experiments/023_phys_query"
MEMBERS=""
for p in $PATHS; do MEMBERS="$MEMBERS $R/$p"; done
tar --exclude='__pycache__' --exclude='*.pyc' --exclude="$E23/logs" --exclude="$E23/results" --exclude="$E23/results*.json" --exclude="$E23/manifests" \
    -czf "$OUT/code023.tgz" -C "$(dirname "$REPO")" $MEMBERS -C "$TMP" BUNDLE_INFO.txt
rm -rf "$TMP"
sha256sum "$OUT/code023.tgz" | tee "$OUT/sha256.txt"
ls -l "$OUT/code023.tgz"
