#!/bin/bash
# One PDB: downloads the mmCIF from the RCSB and runs molechestra separate + protonate (pH 7.4,
# --no-cofactor, no ligand). Usage: run_one.sh PDB BASE
# Variants, in order, only if the previous one fails and the molechestra log suggests it:
#   default -> --keep-ions (metals: F114 fixes the state of the coordinating residues)
#           -> --ignore-het
# Leaves BASE/runs/PDB/ and BASE/runs/PDB.log; the last line is
#   PDB variante=... rc_sep=.. rc_prot=.. N s
# (the "variante=" token is kept: analyse_pkad.py and the logs on disk use it)
PDB=$1
BASE=$2
mkdir -p "$BASE/cif" "$BASE/runs"
CIF="$BASE/cif/$PDB.cif"
if [ ! -s "$CIF" ]; then
    # gunzip on the NTFS fails when copying permissions: decompress through stdout
    curl -s --max-time 120 "https://files.rcsb.org/download/$PDB.cif.gz" \
        | gunzip -c > "$CIF"
fi
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
D="$BASE/runs/$PDB"
LOG="$BASE/runs/$PDB.log"
: > "$LOG"
t0=$(date +%s)
variant=default
extra=()
for attempt in 1 2 3; do
    rm -rf "$D"
    echo "### attempt $attempt variant=$variant ${extra[*]}" >> "$LOG"
    molechestra separate -o "$D" --structure "$CIF" --no-cofactor --ph 7.4 \
        --no-struct-cache "${extra[@]}" >> "$LOG" 2>&1
    rc_sep=$?
    rc_prot=99
    if [ $rc_sep -eq 0 ]; then
        molechestra protonate -o "$D" --ph 7.4 >> "$LOG" 2>&1
        rc_prot=$?
        break
    fi
    if [ $attempt -eq 1 ] && grep -q -- "--keep-ions" "$LOG"; then
        variant=keep-ions; extra=(--keep-ions)
    elif grep -q -- "--ignore-het" "$LOG" && [ "$variant" != ignore-het ]; then
        variant=ignore-het; extra=(--ignore-het)
    else
        break
    fi
done
echo "$PDB variante=$variant rc_sep=$rc_sep rc_prot=$rc_prot $(( $(date +%s) - t0 )) s" | tee -a "$LOG"
