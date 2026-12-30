#!/bin/bash
# Redocking against the crystal on the Astex Diverse Set subset.
# One system per row of ligandos.csv: molechestra all --to dock (the project's
# default docking preset: publication = exh 32, 20 poses, 3 runs, seed 42)
# and then molechestra redock against the co-crystallised ligand.
#
# Usage: run_redock.sh <variant>   variant = ph74 | ccd
set -u
VAR="${1:-ph74}"
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock"
SEL="$BASE/sel"
# The work runs on ext4: on the NTFS, 'dock' aborts because shutil.copy does a
# chmod of the destination (reported bug; same kind as F77). At the end
# everything is copied to the validation disk.
WORK=~/redock_astex
OUT="$WORK/$VAR"
mkdir -p "$OUT"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
cd "$WORK"

COL=smiles_ph74
[ "$VAR" = "ccd" ] && COL=smiles_ccd

# ligandos.csv -> "PDB LIG SMILES" (the SMILES may contain commas: read with csv)
python3 - "$SEL/ligandos.csv" "$COL" > "$OUT/lista.tsv" <<'PY'
import csv, sys
col = sys.argv[2]
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['pdb']}\t{r['lig']}\t{r[col]}")
PY

n=0
while IFS=$'\t' read -r PDB LIG SMI; do
    n=$((n+1))
    D="$OUT/$PDB"
    LOG="$OUT/$PDB.log"
    echo "=== [$n] $PDB $LIG  $SMI" | tee -a "$OUT/progreso.txt"
    t0=$(date +%s)
    taskset -c 0-7 molechestra all --to dock -o "$D" \
        --structure "$SEL/cif/$PDB.cif" \
        --no-cofactor \
        --center-on ligand --ligand-ref-resname "$LIG" \
        --smiles "$SMI" \
        --no-struct-cache \
        > "$LOG" 2>&1
    rc_all=$?
    rc_rd=99
    if [ $rc_all -eq 0 ]; then
        taskset -c 0-7 molechestra redock -o "$D" --redock-resname "$LIG" \
            >> "$LOG" 2>&1
        rc_rd=$?
    fi
    t1=$(date +%s)
    echo "    rc_all=$rc_all rc_redock=$rc_rd  $((t1-t0)) s" \
        | tee -a "$OUT/progreso.txt"
done < "$OUT/lista.tsv"

echo "FINISHED $VAR rc=0"
