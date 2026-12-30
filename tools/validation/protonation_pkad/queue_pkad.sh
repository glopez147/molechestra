#!/bin/bash
# P4: runs run_one.sh on every PDB of sel/pdbs.txt (4 at a time, <= 4 cores)
# and then analyse_pkad.py -> RESUMEN.txt. Last line of the log: rc=N.
# Usage (on the lab server, detached):
#   (setsid nohup bash queue_pkad.sh BASE > BASE/cola.out 2>&1 < /dev/null &)
BASE=${1:-${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/protonacion_pkad}
S="$BASE/scripts"
cd "$BASE" || exit 1
echo "start $(date '+%F %T') $(wc -l < sel/pdbs.txt) PDB"
xargs -P 4 -I{} bash "$S/run_one.sh" {} "$BASE" < sel/pdbs.txt \
    > progreso.txt 2>&1
echo "runs finished $(date '+%F %T'): $(grep -c 'rc_prot=0' progreso.txt) with rc=0"
python3 -I "$S/analyse_pkad.py" "$BASE" > analisis.out 2>&1
rc=$?
echo "analysis rc=$rc $(date '+%F %T')"
echo "rc=$rc"
