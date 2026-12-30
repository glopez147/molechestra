#!/bin/bash
# The SAME as run_pb25.sh but with --dock-engine vina-gpu.
#
# Why it exists: the whole docking validation of the project (Astex with the
# 25 A box, top-1 56.6 % [45.4; 67.1], PROJECT.md §14.3) is measured with Vina
# CPU. Changing the engine invalidates it until it is repeated. This script
# repeats EXACTLY the same experiment -same plan_pb25.csv, same refs/<PDB>.pdb,
# same 25 A box at the same centre, same SMILES at pH 7.4- changing one single
# thing: the engine. Any difference in the success rate is the engine's.
#
# What CANNOT be matched, and is a declared difference of the experiment:
# `exhaustiveness 32` of the 'publication' preset does NOT exist in
# AutoDock-Vina-GPU 2.1 (the option is commented out in its main.cpp and
# num_tasks stays at 1). The search effort is set by --gpu-thread and
# --gpu-search-depth, and HERE THEY ARE LEFT AT the molechestra DEFAULT on purpose:
# what is to be measured is what whoever writes `--dock-engine vina-gpu` gets,
# which is what would have to change the day the default is discussed.
#
# Usage: run_pb25_gpu.sh [PDB ...]   without arguments: the whole plan_pb25.csv
set -u
CPU=~/redock_pb25            # plan_pb25.csv and refs/ come from there (NOT touched)
WORK=~/redock_pb25_gpu       # ext4: on the NTFS the 'dock' stage aborts (chmod)
SEL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock/sel"
PLAN="$CPU/plan_pb25.csv"
GPUBIN=~/vina_gpu_20261119/src/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1/AutoDock-Vina-GPU-2-1
BOOST=~/vina_gpu_20261119/src/boost_1_77_0/stage/lib
CORES=2-7                    # the preparation is still CPU (the lab server is shared)
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
# CAREFUL, the order matters: the binary was linked against the Boost 1.77
# compiled alongside (the lab server does not have it system-wide), and `conda activate`
# OVERWRITES LD_LIBRARY_PATH leaving it at $CONDA_PREFIX/lib, where boost is
# 1.86: another soname, no good. If this export goes BEFORE the activate, it is
# lost and the binary does not start; molechestra only sees an exit code 127 (F231).
export LD_LIBRARY_PATH="$BOOST${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$WORK/sys" "$WORK/logs"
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
    echo "=== [$n] $PDB $LIG stratum=$EST centre=$CEN  $SMI" | tee -a "$WORK/progreso.txt"
    t0=$(date +%s)
    taskset -c $CORES molechestra all --to dock -o "$D" \
        --structure "$SEL/cif/$PDB.cif" \
        --no-cofactor --keep-ions --ignore-het \
        --center-on xyz --center-xyz="$CEN" --box 25,25,25 \
        --smiles "$SMI" \
        --dock-engine vina-gpu --vina-gpu-bin "$GPUBIN" \
        --no-struct-cache \
        > "$LOG" 2>&1
    rc_all=$?
    rc_rd=99
    if [ $rc_all -eq 0 ]; then
        cp -f "$CPU/refs/$PDB.pdb" "$D/pb_ref_1copia.pdb"
        taskset -c $CORES molechestra redock -o "$D" \
            --redock-ref "$D/pb_ref_1copia.pdb" >> "$LOG" 2>&1
        rc_rd=$?
    fi
    t1=$(date +%s)
    # F194: the GPU engine returns CL_OUT_OF_HOST_MEMORY intermittently. It is
    # recorded apart so as not to confuse "the GPU failed" with "the docking
    # failed".
    cl=""
    grep -qi "CL_OUT_OF_HOST_MEMORY" "$LOG" 2>/dev/null && cl=" CL_OUT_OF_HOST_MEMORY"
    echo "    $PDB rc_all=$rc_all rc_redock=$rc_rd  $((t1-t0)) s$cl" \
        | tee -a "$WORK/progreso.txt"
done < "$WORK/lista.tsv"

echo "FINISHED pb25_gpu $(date) n=$n rc=0"
