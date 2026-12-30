#!/bin/bash
# Redocking of the Astex Diverse Set with the PoseBusters box: 25 A cube
# centred on the geometric centre of the heavy atoms of the crystal ligand
# (Buttenschoen et al., Chem Sci 2024, 15, 3130, Table 3).
#
# The molechestra protocol with nothing else touched: 'publication' docking preset
# (exhaustiveness 32, 20 poses, 3 runs seed 42/7961/15880), rigid receptor
# protonated at pH 7.4 with pdb2pqr/PROPKA, ligand ALWAYS from SMILES (species
# at pH 7.4 via obabel -p 7.4). Crystal metals with --keep-ions; the organic
# cofactor, if there is one, molechestra discards (stratum C: not comparable).
#
# Usage: run_pb25.sh [PDB ...]      without arguments: the whole plan_pb25.csv
set -u
WORK=~/redock_pb25           # ext4: on the NTFS the 'dock' stage aborts (chmod)
SEL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock/sel"
PLAN="$WORK/plan_pb25.csv"
CORES=2-7                    # 6 cores (the lab server is shared)
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
cd "$WORK"

SOLO=" $* "
n=0
python3 - "$PLAN" <<'PY' > "$WORK/lista.tsv"
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['pdb']}\t{r['lig']}\t{r['estrato']}\t{r['centro']}\t{r['smiles_ph74']}")
PY

while IFS=$'\t' read -r PDB LIG EST CEN SMI; do
    if [ -n "$*" ] && [[ "$SOLO" != *" $PDB "* ]]; then continue; fi
    n=$((n+1))
    D="$WORK/sys/$PDB"
    LOG="$WORK/logs/$PDB.log"
    mkdir -p "$WORK/sys" "$WORK/logs"
    echo "=== [$n] $PDB $LIG stratum=$EST centre=$CEN  $SMI" | tee -a "$WORK/progreso.txt"
    t0=$(date +%s)
    taskset -c $CORES molechestra all --to dock -o "$D" \
        --structure "$SEL/cif/$PDB.cif" \
        --no-cofactor --keep-ions --ignore-het \
        --center-on xyz --center-xyz="$CEN" --box 25,25,25 \
        --smiles "$SMI" \
        --no-struct-cache \
        > "$LOG" 2>&1
    rc_all=$?
    rc_rd=99
    if [ $rc_all -eq 0 ]; then
        cp -f "$WORK/refs/$PDB.pdb" "$D/pb_ref_1copia.pdb"
        taskset -c $CORES molechestra redock -o "$D" \
            --redock-ref "$D/pb_ref_1copia.pdb" >> "$LOG" 2>&1
        rc_rd=$?
    fi
    t1=$(date +%s)
    echo "    $PDB rc_all=$rc_all rc_redock=$rc_rd  $((t1-t0)) s" \
        | tee -a "$WORK/progreso.txt"
done < "$WORK/lista.tsv"

echo "FINISHED pb25 $(date) n=$n rc=0"
