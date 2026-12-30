#!/bin/bash
# P6 - CPU preparation of the p38alpha + ligand complexes of the OpenFF benchmark.
#
# Per ligand of set/lista.tsv:
#   1) molechestra all --to dock   (benchmark receptor, box centred on the
#      centroid of the reference poses, ligand from SMILES)
#   2) molechestra redock --redock-ref set/ref/<lig>.sdf  -> RMSD of the 20 poses
#      against the reference pose
#   3) choose_pose.py -> the pose with the LOWEST RMSD; if none is within 2.0 A
#      the ligand is EXCLUDED (without the right pose MM/GBSA does not measure
#      what we want to compare)
#   4) molechestra all --from param --to md-inputs --use-pose N
#      5 replicas x 2 ns, HMR (dt 4 fs), AM1-BCC (this env has no Psi4)
#
# Usage: prep_p38.sh [only_these_names...]   (no arguments: all 12)
set -u
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/mmgbsa"
SET=$BASE/set
SEEDS="42,7961,15880,2718,31415"
CORES=0-3

source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
cd "$BASE" || exit 2
CENTRE=$(cat "$SET/centro.txt")
mkdir -p logs
: > poses.tsv.tmp

ONLY="$*"
n=0
while IFS=$'\t' read -r NAME SMI IC50 UNI ERR DG; do
    [ "$NAME" = "name" ] && continue
    if [ -n "$ONLY" ]; then case " $ONLY " in *" $NAME "*) ;; *) continue ;; esac; fi
    n=$((n + 1))
    D="$BASE/sys/$NAME"
    LOG="$BASE/logs/$NAME.log"
    echo "=== [$n] $NAME  IC50=$IC50 $UNI  dG=$DG" | tee -a "$BASE/progreso.txt"
    t0=$(date +%s)

    taskset -c $CORES molechestra all --to dock -o "$D" \
        --structure "$SET/receptor.pdb" \
        --smiles "$SMI" \
        --no-cofactor \
        --center-on xyz --center-xyz="$CENTRE" \
        --no-struct-cache \
        > "$LOG" 2>&1
    rc_dock=$?

    rc_rd=99; POSE=""; RMSD=""
    if [ $rc_dock -eq 0 ]; then
        taskset -c $CORES molechestra redock -o "$D" \
            --redock-ref "$SET/ref/$NAME.sdf" >> "$LOG" 2>&1
        rc_rd=$?
    fi

    rc_prep=99
    if [ $rc_rd -eq 0 ]; then
        LINE=$(python3 "$BASE/choose_pose.py" "$D/redock.json")
        POSE=$(echo "$LINE" | cut -f1)
        RMSD=$(echo "$LINE" | cut -f2)
        if [ "$POSE" = "0" ]; then
            echo "    EXCLUDED: no pose within <= 2.0 A (best $RMSD A)" \
                | tee -a "$BASE/progreso.txt"
            printf '%s\t%s\t%s\tEXCLUIDO\n' "$NAME" "$POSE" "$RMSD" >> poses.tsv.tmp
            continue
        fi
        taskset -c $CORES molechestra all --from param --to md-inputs -o "$D" \
            --use-pose "$POSE" \
            --am1bcc \
            --hmr --prod-ns 2 --replicas 5 --seeds "$SEEDS" \
            --engine pmemd.cuda \
            >> "$LOG" 2>&1
        rc_prep=$?
        printf '%s\t%s\t%s\trc_prep=%s\n' "$NAME" "$POSE" "$RMSD" "$rc_prep" >> poses.tsv.tmp
    else
        printf '%s\t-\t-\trc_dock=%s rc_redock=%s\n' "$NAME" "$rc_dock" "$rc_rd" >> poses.tsv.tmp
    fi

    t1=$(date +%s)
    echo "    rc_dock=$rc_dock rc_redock=$rc_rd pose=$POSE rmsd=$RMSD rc_prep=$rc_prep  $((t1 - t0)) s" \
        | tee -a "$BASE/progreso.txt"
done < "$SET/lista.tsv"

mv poses.tsv.tmp poses.tsv
echo "ready for MD:"
awk -F'\t' '$4=="rc_prep=0"{print "  "$1" pose "$2" rmsd "$3}' poses.tsv
echo "PREPARATION FINISHED rc=0"
