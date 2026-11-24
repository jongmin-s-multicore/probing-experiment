#!/usr/bin/env bash
# Sequential main run, stops at the first stage whose driver log lacks rc 0 (colab exec's own exit code is unreliable with sys.exit).
cd "$(dirname "$0")/../.." ; L=logs/colab_20261124_main
step(){ n=$1; shift; echo "== $n $(date +%T)"; colab exec -s exp020 --timeout 5000 "$@" -f colab/colab_cli_main.py > $L/$n.txt 2>&1; }
step prep --env STEP=prep
grep -q "'stage': 'prep'.*'rc': 0" $L/prep.txt || { echo STOP prep; exit 1; }
for r in single_ind:0 single_ind:1 single_ind:2 multi_60_ind_160:0 multi_60_ind_160:1 multi_60_ind_160:2; do
  n=extract_${r/:/_s}; step $n --env STEP=extract --env RUN=$r
  grep -qE "'stage': 'extract'.*'rc': 0|already extracted" $L/$n.txt || { echo STOP $n; exit 1; }
done
echo "ALL EXTRACTED $(date +%T)"
