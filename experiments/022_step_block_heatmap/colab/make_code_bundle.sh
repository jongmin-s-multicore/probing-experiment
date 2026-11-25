#!/usr/bin/env bash
# Builds ONLY code022.tgz (no download, no Drive access, no Colab). Contents: experiments/022_step_block_heatmap (code, config, README/CHANGES; without logs, results, analysis, caches, __pycache__)
# + experiments/006_size_readout_reanalysis/{src,results.json} + experiments/004_depth_truncation/src + experiments/002_single_size_sweep/{src,config.yaml,colab/requirements_colab.txt}
# + experiments/020_spatial_drift/data/action_stats.json. All imported, never modified. BUNDLE_INFO.txt (git HEAD, dirty flag of the bundled paths, UTC time) is added at the tar root.
# The sha256 of the tarball is printed and written next to it; the Colab driver records it (and the git commit string you pass as GIT_COMMIT) in results.
set -euo pipefail
OUT="${1:-$HOME/mylab_cache/exp022/code_bundle}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$(basename "$REPO")"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
PATHS="experiments/022_step_block_heatmap experiments/006_size_readout_reanalysis/src experiments/006_size_readout_reanalysis/results.json experiments/004_depth_truncation/src experiments/002_single_size_sweep/src experiments/002_single_size_sweep/config.yaml experiments/002_single_size_sweep/colab/requirements_colab.txt experiments/020_spatial_drift/data/action_stats.json"
{
  echo "git_head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_dirty_bundled_paths: $(cd "$REPO" && git status --porcelain -- $PATHS 2>/dev/null | wc -l)"
  echo "built_utc: $(date -u +%FT%TZ)"
} > "$TMP/BUNDLE_INFO.txt"
E22="$R/experiments/022_step_block_heatmap"
MEMBERS=""
for p in $PATHS; do MEMBERS="$MEMBERS $R/$p"; done
tar --exclude='__pycache__' --exclude='*.pyc' --exclude="$E22/logs" --exclude="$E22/results" --exclude="$E22/analysis" --exclude="$E22/results*.json" --exclude="$E22/BUNDLE_INFO.txt" \
    -czf "$OUT/code022.tgz" -C "$(dirname "$REPO")" $MEMBERS -C "$TMP" BUNDLE_INFO.txt
rm -rf "$TMP"
sha256sum "$OUT/code022.tgz" | tee "$OUT/sha256.txt"
ls -l "$OUT/code022.tgz"
tar -tzf "$OUT/code022.tgz" | awk -F/ '{print $1"/"$2"/"$3}' | sort | uniq -c
