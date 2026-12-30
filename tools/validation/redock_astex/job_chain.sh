#!/bin/bash
# Full chain of the redocking against the crystal, detached from the session.
#  1) waits for the ph74 run that is already under way to finish
#  2) runs the 'ccd' variant (neutral CCD SMILES: protonation control)
#  3) analyses both (tabla_rmsd.csv + statistics with Wilson CIs)
#  4) copies everything to the validation disk on the NTFS
set -u
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock"
WORK=~/redock_astex
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra

echo "[chain] $(date) waiting for the ph74 run"
# ph74.out ends with the line 'FINISHED ph74 rc=0' ('TERMINADO ph74' in the
# outputs of runs made before the translation)
while ! grep -qE "^(FINISHED|TERMINADO) ph74" "$WORK/ph74.out" 2>/dev/null; do
    if ! pgrep -f "run_redock.sh ph74" > /dev/null; then
        echo "[chain] the ph74 run is no longer running and left no final line"
        break
    fi
    sleep 60
done
echo "[chain] $(date) ph74 done: $(grep -c 'rc_all' "$WORK/ph74.out") systems"

echo "[chain] $(date) starting the ccd variant"
bash "$BASE/run_redock.sh" ccd > "$WORK/ccd.out" 2>&1
echo "[chain] $(date) ccd rc=$?"

echo "[chain] $(date) analysis"
python3 "$BASE/sel/analyse_redock.py" "$WORK/ph74" "$WORK/ccd" \
    > "$WORK/RESULTADOS.txt" 2>&1
echo "[chain] analysis rc=$?"

echo "[chain] $(date) copying to $BASE"
mkdir -p "$BASE/resultados"
cp -f "$WORK/RESULTADOS.txt" "$WORK/ph74.out" "$WORK/ccd.out" \
      "$BASE/resultados/" 2>/dev/null
for v in ph74 ccd; do
    mkdir -p "$BASE/resultados/$v"
    cp -f "$WORK/$v/tabla_rmsd.csv" "$WORK/$v/progreso.txt" \
          "$WORK/$v/lista.tsv" "$BASE/resultados/$v/" 2>/dev/null
    for d in "$WORK/$v"/*/; do
        s=$(basename "$d")
        mkdir -p "$BASE/resultados/$v/$s"
        cp -f "$d/redock.json" "$d/dock_energies.json" "$d/state.json" \
              "$d/dock_out.pdbqt" "$d/lig.sdf" \
              "$BASE/resultados/$v/$s/" 2>/dev/null
    done
    cp -f "$WORK/$v"/*.log "$BASE/resultados/$v/" 2>/dev/null
done
echo "[chain] FINISHED $(date) rc=0"
