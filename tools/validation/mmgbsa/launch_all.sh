#!/usr/bin/env bash
# P6 - chains, detached from the session: preparation of the 12 complexes and,
# only once it finishes, the queueing of the two GPU jobs. That way the queue
# never finds a half-prepared system (it would skip them and send them to
# fallidos/ with no retry).
# Launch: (setsid nohup bash launch_all.sh > lanzar_todo.out 2>&1 < /dev/null &)
set -uo pipefail
VAL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111"
BASE=$VAL/mmgbsa
QUEUE=$VAL/cola_gpu/pendientes
cd "$BASE" || exit 2
echo "[$(date -Is)] starting preparation of the 12" | tee -a estado.txt

bash "$BASE/prep_p38.sh" >> "$BASE/prep.out" 2>&1
rc_prep=$?
echo "[$(date -Is)] preparation rc=$rc_prep" | tee -a estado.txt
ready=$(awk -F'\t' '$4=="rc_prep=0"{n++} END{print n+0}' "$BASE/poses.tsv")
echo "[$(date -Is)] complexes ready for MD: $ready" | tee -a estado.txt

if [ "$ready" -lt 4 ]; then
    echo "[$(date -Is)] fewer than 4 complexes ready: NOTHING is queued (a ranking" \
         "with n<4 cannot be computed). Check logs/." | tee -a estado.txt
    echo "rc=3"
    exit 3
fi

cp "$BASE/cola/P6_p38_1.sh" "$BASE/cola/P6_p38_2.sh" "$QUEUE/"
echo "[$(date -Is)] queued P6_p38_1.sh and P6_p38_2.sh in $QUEUE" | tee -a estado.txt
ls -l "$QUEUE" | tee -a estado.txt
echo "rc=0"
