#!/usr/bin/env bash
# Builds ONLY code020.tgz (no download, no Drive access). Contents: experiments/020_spatial_drift (code, config, data/action_stats.json, README/CHANGES; without logs, results, caches, __pycache__)
# + experiments/002_single_size_sweep/{src,config.yaml,colab/requirements_colab.txt} + experiments/018_size_oracle_cond/src (imported, never modified).
set -euo pipefail
OUT="${1:-$HOME/mylab_cache/exp020/code_bundle}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$(basename "$REPO")"
mkdir -p "$OUT"
tar --exclude='__pycache__' --exclude='*.pyc' --exclude="$R/experiments/020_spatial_drift/logs" --exclude="$R/experiments/020_spatial_drift/results" --exclude="$R/experiments/020_spatial_drift/results*.json" \
    -czf "$OUT/code020.tgz" -C "$(dirname "$REPO")" "$R/experiments/020_spatial_drift" "$R/experiments/002_single_size_sweep/src" "$R/experiments/002_single_size_sweep/config.yaml" \
    "$R/experiments/002_single_size_sweep/colab/requirements_colab.txt" "$R/experiments/018_size_oracle_cond/src"
sha256sum "$OUT/code020.tgz" | tee "$OUT/sha256.txt"
ls -l "$OUT/code020.tgz"
tar -tzf "$OUT/code020.tgz" | awk -F/ '{print $1"/"$2"/"$3}' | sort | uniq -c
