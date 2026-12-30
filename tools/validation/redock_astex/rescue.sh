#!/bin/bash
# Third link: the 3 systems that pdb2pqr rejected (1UNL and 2BSM because of
# residues with an incomplete backbone, 1UOU because of an internal pdb2pqr
# AttributeError) are retried ONCE with --on-gaps model (PDBFixer rebuilds the
# gaps). It is a DIFFERENT protocol from the main run and is reported apart.
set -u
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock"
WORK=~/redock_astex
OUT="$WORK/ph74_gaps"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
mkdir -p "$OUT"
cd "$WORK"

echo "[rescue] $(date) waiting for the main chain"
# '[cadena] TERMINADO' is what job_chain.sh wrote before the translation
while ! grep -qE "^\[(chain|cadena)\] (FINISHED|TERMINADO)" "$WORK/cadena.out" 2>/dev/null; do
    if ! pgrep -f "job_chain.sh" > /dev/null; then
        echo "[rescue] job_chain.sh is no longer running and left no final line"
        break
    fi
    sleep 60
done

grep -E "^(1UNL|1UOU|2BSM)\b" "$WORK/ph74/lista.tsv" > "$OUT/lista.tsv"
while IFS=$'\t' read -r PDB LIG SMI; do
    echo "=== $PDB $LIG" | tee -a "$OUT/progreso.txt"
    t0=$(date +%s)
    taskset -c 0-7 molechestra all --to dock -o "$OUT/$PDB" \
        --structure "$BASE/sel/cif/$PDB.cif" \
        --no-cofactor \
        --center-on ligand --ligand-ref-resname "$LIG" \
        --smiles "$SMI" \
        --on-gaps model --max-gap 12 \
        --no-struct-cache \
        > "$OUT/$PDB.log" 2>&1
    rc=$?
    rcr=99
    if [ $rc -eq 0 ]; then
        taskset -c 0-7 molechestra redock -o "$OUT/$PDB" --redock-resname "$LIG" \
            >> "$OUT/$PDB.log" 2>&1
        rcr=$?
    fi
    echo "    rc_all=$rc rc_redock=$rcr  $(( $(date +%s) - t0 )) s" \
        | tee -a "$OUT/progreso.txt"
done < "$OUT/lista.tsv"

python3 "$BASE/sel/analyse_redock.py" "$OUT" > "$WORK/RESULTADOS_gaps.txt" 2>&1
echo "[rescue] analysis rc=$?"

mkdir -p "$BASE/resultados/ph74_gaps"
cp -f "$WORK/RESULTADOS_gaps.txt" "$BASE/resultados/" 2>/dev/null
cp -f "$OUT/tabla_rmsd.csv" "$OUT/progreso.txt" "$OUT"/*.log \
      "$BASE/resultados/ph74_gaps/" 2>/dev/null
for d in "$OUT"/*/; do
    s=$(basename "$d")
    mkdir -p "$BASE/resultados/ph74_gaps/$s"
    cp -f "$d/redock.json" "$d/dock_energies.json" "$d/state.json" \
          "$BASE/resultados/ph74_gaps/$s/" 2>/dev/null
done
echo "[rescue] FINISHED $(date) rc=0"
