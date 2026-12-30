#!/bin/bash
# F568 harvest: leaflet composition along eq6 and production of each replica.
# Usage: setsid nohup bash harvest_leaflets.sh SYSDIR OUTDIR CODE CONDA_SH > log 2>&1 < /dev/null &
set -u
S=$1; O=$2; CODE=$3; CONDA_SH=$4
H=$(cd "$(dirname "$0")" && pwd)
source "$CONDA_SH"
conda activate molechestra
export PYTHONPATH=$CODE
export OMP_NUM_THREADS=2
mkdir -p "$O"
echo "start $(date '+%F %T')"
PIDS=""
for r in "$S"/rep*; do
  n=$(basename "$r")
  ( python3 "$H/leaflet_comp.py" "$S/SYS.prmtop" 10 "$O/leaf_${n}_prod" $(ls "$r"/md.[0-9][0-9][0-9].nc) > "$O/leaf_${n}_prod.log" 2>&1; echo "rc=$?" >> "$O/leaf_${n}_prod.log" ) &
  PIDS="$PIDS $!"
  ( python3 "$H/leaflet_comp.py" "$S/SYS.prmtop" 50 "$O/leaf_${n}_eq6" "$r/eq6.nc" > "$O/leaf_${n}_eq6.log" 2>&1; echo "rc=$?" >> "$O/leaf_${n}_eq6.log" ) &
  PIDS="$PIDS $!"
done
wait $PIDS
rc=0
for f in "$O"/leaf_*.log; do tail -n 1 "$f" | grep -q "^rc=0" || { echo "FAILED $f"; rc=1; }; done
echo "end $(date '+%F %T')"
echo "rc=$rc"
