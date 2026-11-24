#!/usr/bin/env bash
# Builds ONLY code021.tgz (no download, no Drive access, no Colab). Contents: experiments/021_c3_decompose (code, config, data/ref020_c3.json, README/CHANGES; without logs, results, caches, __pycache__)
# + experiments/020_spatial_drift/{src,config.yaml,data,colab} (imported, never modified; data/action_stats.json is needed) + experiments/002_single_size_sweep/{src,config.yaml,colab/requirements_colab.txt}
# + experiments/018_size_oracle_cond/src. BUNDLE_INFO.txt (git HEAD, dirty flag of the bundled paths, UTC time) is added at the tar root.
# The sha256 of the tarball is printed and written next to it; the Colab driver records it (and the git commit string you pass as GIT_COMMIT) in results.json.
set -euo pipefail
OUT="${1:-$HOME/mylab_cache/exp021/code_bundle}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$(basename "$REPO")"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
{
  echo "git_head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_dirty_bundled_paths: $(git -C "$REPO" status --porcelain -- experiments/021_c3_decompose experiments/020_spatial_drift/src experiments/020_spatial_drift/config.yaml experiments/020_spatial_drift/data experiments/002_single_size_sweep/src experiments/002_single_size_sweep/config.yaml experiments/018_size_oracle_cond/src 2>/dev/null | wc -l)"
  echo "built_utc: $(date -u +%FT%TZ)"
} > "$TMP/BUNDLE_INFO.txt"
E21="$R/experiments/021_c3_decompose"; E20="$R/experiments/020_spatial_drift"
tar --exclude='__pycache__' --exclude='*.pyc' --exclude="$E21/logs" --exclude="$E21/results" --exclude="$E21/results*.json" --exclude="$E21/BUNDLE_INFO.txt" \
    -czf "$OUT/code021.tgz" -C "$(dirname "$REPO")" "$E21" "$E20/src" "$E20/config.yaml" "$E20/data" "$E20/colab" \
    "$R/experiments/002_single_size_sweep/src" "$R/experiments/002_single_size_sweep/config.yaml" "$R/experiments/002_single_size_sweep/colab/requirements_colab.txt" \
    "$R/experiments/018_size_oracle_cond/src" -C "$TMP" BUNDLE_INFO.txt
rm -rf "$TMP"
sha256sum "$OUT/code021.tgz" | tee "$OUT/sha256.txt"
ls -l "$OUT/code021.tgz"
tar -tzf "$OUT/code021.tgz" | awk -F/ '{print $1"/"$2"/"$3}' | sort | uniq -c
