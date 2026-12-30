#!/bin/bash
# The three that do not get as far as docking (1UNL, 1UOU, 2BSM): pdb2pqr30
# aborts because a residue of the chain has a mutilated backbone ("Too few
# atoms present to reconstruct or cap residue GLY D 294"), which is not a gap
# and --on-gaps model does not cover. Way out without touching the code: filter
# the structure from outside (rescue_backbone.py) and dock the filtered mmCIF
# with the same 25 A box protocol. It waits for the main run to finish so as
# not to use more cores than agreed.
set -u
SCR=~/redock_pb
PB25=~/redock_pb25
VAL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111"
SEL=$VAL/redock/sel
DEST=$VAL/redock_posebusters
WORK="$PB25/rescate"
CORES=2-7
source ~/anaconda3/etc/profile.d/conda.sh

echo "[rescue] $(date) waiting for run_pb25.sh"
while pgrep -f run_pb25.sh > /dev/null; do sleep 120; done
echo "[rescue] $(date) starting"
conda activate molechestra
mkdir -p "$WORK/cif" "$WORK/logs"
cd "$WORK"

for PDB in 1UNL 1UOU 2BSM; do
    L=$(grep "^$PDB," "$PB25/plan_pb25.csv" | head -1)
    [ -n "$L" ] || { echo "[rescue] $PDB is not in plan_pb25.csv"; continue; }
    CEN=$(python3 -c "
import csv,sys
for r in csv.DictReader(open('$PB25/plan_pb25.csv')):
    if r['pdb']=='$PDB': print(r['centro'])")
    SMI=$(python3 -c "
import csv,sys
for r in csv.DictReader(open('$PB25/plan_pb25.csv')):
    if r['pdb']=='$PDB': print(r['smiles_ph74'])")
    echo "=== [rescue] $PDB centre=$CEN  $SMI" | tee -a "$WORK/progreso.txt"
    python3 "$SCR/rescue_backbone.py" "$SEL/cif/$PDB.cif" \
        "$WORK/cif/$PDB.cif" 2>&1 | tee -a "$WORK/progreso.txt"
    D="$WORK/$PDB"
    LOG="$WORK/logs/$PDB.log"
    t0=$(date +%s)
    taskset -c $CORES molechestra all --to dock -o "$D" \
        --structure "$WORK/cif/$PDB.cif" \
        --no-cofactor --keep-ions --ignore-het --on-gaps ter \
        --center-on xyz --center-xyz="$CEN" --box 25,25,25 \
        --smiles "$SMI" --no-struct-cache > "$LOG" 2>&1
    rc_all=$?
    rc_rd=99
    if [ $rc_all -eq 0 ]; then
        cp -f "$PB25/refs/$PDB.pdb" "$D/pb_ref_1copia.pdb"
        taskset -c $CORES molechestra redock -o "$D" \
            --redock-ref "$D/pb_ref_1copia.pdb" >> "$LOG" 2>&1
        rc_rd=$?
    fi
    t1=$(date +%s)
    echo "    $PDB rc_all=$rc_all rc_redock=$rc_rd  $((t1-t0)) s" \
        | tee -a "$WORK/progreso.txt"
done

echo "[rescue] $(date) PoseBusters"
bash "$SCR/run_pb.sh" "$WORK" > "$WORK/pb_bust.out" 2>&1
conda activate pbval
cd "$WORK"
python3 "$SCR/analyse_pb.py" "$WORK" > "$WORK/analisis.log" 2>&1
mkdir -p "$DEST/rescate"
cp -f "$WORK/RESUMEN.txt" "$DEST/rescate/RESCATE.txt" 2>/dev/null
cp -f "$WORK/progreso.txt" "$WORK"/pb_top1.csv "$WORK"/pb_best.csv \
      "$DEST/rescate/" 2>/dev/null
cp -f "$WORK/logs"/*.log "$DEST/rescate/" 2>/dev/null
echo "[rescue] FINISHED $(date) rc=0"
