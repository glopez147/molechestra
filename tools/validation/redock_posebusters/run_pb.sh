#!/bin/bash
# PoseBusters (redock mode) on an molechestra redocking that has ALREADY been run.
# Usage: run_pb.sh <variant_dir> [<variant_dir> ...]
#   e.g. run_pb.sh ~/redock_astex/ph74 ~/redock_astex/ccd
# Leaves, in each <variant_dir>:  pb_top1.csv  pb_best.csv  (long bust CSV)
set -u
SCR=~/redock_pb
source ~/anaconda3/etc/profile.d/conda.sh

for VAR in "$@"; do
    [ -d "$VAR" ] || { echo "[pb] $VAR does not exist"; continue; }
    echo "=== [pb] $(date) exporting SDF of $VAR"
    conda activate molechestra
    : > "$VAR/pb_export.log"
    for D in "$VAR"/*/; do
        S=$(basename "$D")
        [ -f "$D/redock.json" ] || { echo "SKIP $S without redock.json" >> "$VAR/pb_export.log"; continue; }
        # resname of the crystal ligand: redock.json records it. 'ligando' is
        # what the key said in the runs made before the translation.
        RES=$(python3 -c "
import json,re,sys
d=json.load(open('$D/redock.json'))
m=re.search(r\"ligand[o]? '([^']+)'\", d['referencia'])
print(m.group(1) if m else '')
")
        REF=""
        [ -f "$D/pb_ref_1copia.pdb" ] && REF="$D/pb_ref_1copia.pdb"
        python3 "$SCR/export_sdf.py" "$D" "$RES" $REF >> "$VAR/pb_export.log" 2>&1
    done
    grep -c '^OK' "$VAR/pb_export.log" | xargs echo "[pb] exported OK:"
    grep '^ERROR\|^SKIP' "$VAR/pb_export.log" || true

    conda activate pbval
    for KIND in top1 best; do
        T="$VAR/tabla_$KIND.csv"
        echo "mol_pred,mol_true,mol_cond" > "$T"
        for D in "$VAR"/*/; do
            P="$D/pb/pose_$KIND.sdf"
            [ -f "$P" ] || continue
            echo "$(readlink -f "$P"),$(readlink -f "$D/pb/cristal.sdf"),$(readlink -f "$D/pb/proteina.pdb")" >> "$T"
        done
        n=$(( $(wc -l < "$T") - 1 ))
        echo "=== [pb] $(date) bust $KIND on $n systems of $VAR"
        bust -t "$T" --outfmt csv --full-report > "$VAR/pb_$KIND.csv" 2> "$VAR/pb_$KIND.err"
        echo "[pb] bust $KIND rc=$?  rows=$(( $(wc -l < "$VAR/pb_$KIND.csv") - 1 ))"
        tail -3 "$VAR/pb_$KIND.err" || true
    done
done
echo "[pb] FINISHED $(date) rc=0"
