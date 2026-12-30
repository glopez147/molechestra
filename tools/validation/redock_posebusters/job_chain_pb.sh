#!/bin/bash
# Detached chain of the PoseBusters validation (P2):
#  1) waits for the 25 A box run to finish (run_pb25.sh)
#  2) PoseBusters on that run and on the two already done (ph74, ccd)
#  3) a single RESUMEN.txt with the rates and the checks that fail
#  4) copies everything to the validation disk on the NTFS
# It leaves RESUMEN.txt ONLY when it finishes.
set -u
SCR=~/redock_pb
PB25=~/redock_pb25
DEST="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock_posebusters"
source ~/anaconda3/etc/profile.d/conda.sh

echo "[chain] $(date) waiting for run_pb25.sh"
# 'TERMINADO pb25' is what the runs made before the translation wrote
while ! grep -qE "^(FINISHED|TERMINADO) pb25" "$PB25/pb25.out" 2>/dev/null; do
    if ! pgrep -f run_pb25.sh > /dev/null; then
        echo "[chain] run_pb25.sh is no longer running and left no final line"
        break
    fi
    sleep 120
done
echo "[chain] $(date) run finished: $(grep -c rc_all "$PB25/progreso.txt") systems"

# strata for the analysis (A/B/C, see prepare_pb25.py)
conda activate molechestra
python3 - "$PB25/plan_pb25.csv" > "$PB25/sys/plan_estratos.csv" <<'PY'
import csv, sys
print("pdb,estrato")
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['pdb']},{r['estrato']}")
PY

echo "[chain] $(date) PoseBusters on the 25 A box"
bash "$SCR/run_pb.sh" "$PB25/sys" > "$PB25/pb_bust.out" 2>&1
echo "[chain] bust rc=$?"

echo "[chain] $(date) analysis"
mkdir -p "$DEST"
cd "$DEST"
conda activate pbval
python3 "$SCR/analyse_pb.py" ~/redock_astex/ph74 ~/redock_astex/ccd \
        "$PB25/sys" > "$DEST/analisis.log" 2>&1
echo "[chain] analysis rc=$?  -> $DEST/RESUMEN.txt"

echo "[chain] $(date) copying the evidence"
for V in ~/redock_astex/ph74 ~/redock_astex/ccd "$PB25/sys"; do
    N=$(basename "$(dirname "$V")")_$(basename "$V")
    mkdir -p "$DEST/$N"
    cp -f "$V"/pb_top1.csv "$V"/pb_best.csv "$V"/pb_export.log \
          "$V"/plan_estratos.csv "$DEST/$N/" 2>/dev/null
done
cp -f "$PB25"/plan_pb25.csv "$PB25"/excluidos_pb25.csv "$PB25"/progreso.txt \
      "$PB25"/pb25.out "$DEST/" 2>/dev/null
cp -f "$SCR"/*.py "$SCR"/*.sh "$DEST/" 2>/dev/null
echo "[chain] FINISHED $(date) rc=0"
