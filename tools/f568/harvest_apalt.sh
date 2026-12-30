#!/bin/bash
# F568 harvest: A_p with equal-thickness slabs + P31 depth per leaflet, per replica.
# Usage: setsid nohup bash harvest_apalt.sh SYSDIR OUTDIR CODE CONDA_SH > log 2>&1 < /dev/null &
set -u
S=$1; O=$2; CODE=$3; CONDA_SH=$4
H=$(cd "$(dirname "$0")" && pwd)
source "$CONDA_SH"
conda activate molechestra
export PYTHONPATH=$CODE
export OMP_NUM_THREADS=2
echo "start $(date '+%F %T')"
PIDS=""
for r in "$S"/rep*; do
  n=$(basename "$r")
  ( python3 "$H/ap_alt.py" "$H" "$S/SYS.prmtop" 10 "$O/apalt_${n}.json" $(ls "$r"/md.[0-9][0-9][0-9].nc) > "$O/apalt_${n}.log" 2>&1; echo "rc=$?" >> "$O/apalt_${n}.log" ) &
  PIDS="$PIDS $!"
done
wait $PIDS
rc=0
for f in "$O"/apalt_*.log; do tail -n 1 "$f" | grep -q "^rc=0" || { echo "FAILED $f"; rc=1; }; done
echo "end $(date '+%F %T')"
echo "rc=$rc"
