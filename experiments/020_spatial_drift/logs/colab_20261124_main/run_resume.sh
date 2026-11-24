#!/usr/bin/env bash
# Resume after "Connection was lost" (model 4 never started remotely). prep is not rerun. Each model: max 2 connection retries, 15 min limit each; finished models are skipped by the driver.
cd "$(dirname "$0")/../.." ; L=logs/colab_20261124_main
for r in multi_60_ind_160:0 multi_60_ind_160:1 multi_60_ind_160:2; do
  n=extract_${r/:/_s}; ok=0
  for t in 1 2; do
    echo "== $n try $t $(date +%T)"; timeout 900 colab exec -s exp020 --timeout 850 --env STEP=extract --env RUN=$r -f colab/colab_cli_main.py > $L/$n.resume$t.txt 2>&1
    if grep -qE "'stage': 'extract'.*'rc': 0|already extracted" $L/$n.resume$t.txt; then ok=1; break; fi
    grep -q 'Connection was lost' $L/$n.resume$t.txt || { echo "STOP $n (not a connection error)"; exit 1; }
    sleep 20
  done
  [ $ok = 1 ] || { echo "STOP $n after connection retries"; exit 1; }
done
echo "ALL EXTRACTED $(date +%T)"
