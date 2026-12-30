#!/bin/bash
# Detached chain of 2026-11-20: what was left open from PROJECT 12.22 and
# needs a machine. It runs on the lab server (the plan, the refs and the GPU binary are
# there). None of this changes defaults: it MEASURES.
#
# The three questions it answers, in order:
#
#  1) Does the GPU with MORE effort close the gap with CPU?  12.22 compares
#     "GPU with the published parameters" (thread 8000, heuristic search_depth,
#     which is Eq. 8 of the paper) against "CPU with the publishable preset"
#     (exhaustiveness 32 = 4x the Vina default). The asymmetry of effort is on
#     the CPU side. Raising search_depth has NO published backing -the
#     Vina-GPU 2.1 paper publishes no sweep for 2.1-, so this is an EXPERIMENT
#     OF OURS and is declared as such. Values 25 and 50: the heuristic falls at
#     ~6-15 for these ligands (Eq. 8), that is, 2-8x more.
#
#  2) How much of the gap is "old code" and not "engine"?  The CPU run of 12.22
#     is from 11-12/11 and the GPU one from 20/11: 7 systems work only on GPU
#     and 3 only on CPU, and that is why the comparison goes over 71 and not
#     over 84. The CPU one is redone with today's code, with the SAME flags and
#     the same 6 cores: the only difference is the molechestra version.
#
#  3) F194 (CL_OUT_OF_HOST_MEMORY, P1, open and without a cause): it did not
#     show up in the 252 logs of 20/11. These two GPU batches are ~168 more
#     invocations of the binary; at the end how many failed is counted.
#
# Order: the two GPU ones first (fast, ~20-30 min each), then the CPU one
# (long, ~3-5 h), and at the end PoseBusters and the paired comparisons. That
# way there are partial results early.
#
# Launch with:
#   (setsid nohup bash ~/redock_pb/job_chain_20261120.sh \
#       > ~/cadena_20261120.out 2>&1 < /dev/null &)
set -u

VAL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111"
SEL=$VAL/redock/sel
PLAN=~/redock_pb25/plan_pb25.csv
REFS=~/redock_pb25/refs
GPUBIN=~/vina_gpu_20261119/src/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1/AutoDock-Vina-GPU-2-1
BOOST=~/vina_gpu_20261119/src/boost_1_77_0/stage/lib
CORES=2-7                    # 6 of 16: the lab server is shared
DEST=$VAL/redock_posebusters/cadena_20261120

source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
# CAREFUL with the order: `conda activate` OVERWRITES LD_LIBRARY_PATH with
# $CONDA_PREFIX/lib, where boost is another version. If this export goes
# before, the binary does not start and molechestra only sees an exit code 127
# (F231).
export LD_LIBRARY_PATH="$BOOST${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

molechestra --version 2>/dev/null | head -1
echo "[chain] $(date) starting. molechestra: $(which molechestra)"

# --------------------------------------------------------------------------- #
# one batch = the 84 systems of the plan with one set of flags                 #
# --------------------------------------------------------------------------- #
batch() {
    local WORK="$1"; shift
    local LABEL="$1"; shift             # the rest are extra flags of 'dock'
    mkdir -p "$WORK/sys" "$WORK/logs"
    : > "$WORK/progreso.txt"
    echo "[chain] $(date) BATCH $LABEL -> $WORK  (extra: $*)"
    local n=0
    while IFS=$'\t' read -r PDB LIG EST CEN SMI; do
        n=$((n+1))
        local D="$WORK/sys/$PDB" LOG="$WORK/logs/$PDB.log"
        local t0=$(date +%s)
        taskset -c $CORES molechestra all --to dock -o "$D" \
            --structure "$SEL/cif/$PDB.cif" \
            --no-cofactor --keep-ions --ignore-het \
            --center-on xyz --center-xyz="$CEN" --box 25,25,25 \
            --smiles "$SMI" \
            --no-struct-cache "$@" \
            > "$LOG" 2>&1
        local rc_all=$? rc_rd=99
        if [ $rc_all -eq 0 ]; then
            cp -f "$REFS/$PDB.pdb" "$D/pb_ref_1copia.pdb"
            taskset -c $CORES molechestra redock -o "$D" \
                --redock-ref "$D/pb_ref_1copia.pdb" >> "$LOG" 2>&1
            rc_rd=$?
        fi
        local t1=$(date +%s) cl=""
        grep -qi "CL_OUT_OF_HOST_MEMORY" "$LOG" 2>/dev/null \
            && cl=" CL_OUT_OF_HOST_MEMORY"
        echo "[$n] $PDB rc_all=$rc_all rc_redock=$rc_rd $((t1-t0))s$cl" \
            | tee -a "$WORK/progreso.txt"
    done < ~/redock_pb/lista_cadena.tsv
    echo "[chain] BATCH $LABEL finished $(date) n=$n" \
        | tee -a "$WORK/progreso.txt"
}

python3 - "$PLAN" > ~/redock_pb/lista_cadena.tsv <<'PY'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['pdb']}\t{r['lig']}\t{r['estrato']}\t{r['centro']}\t{r['smiles_ph74']}")
PY
echo "[chain] plan: $(wc -l < ~/redock_pb/lista_cadena.tsv) systems"

# 1) GPU with more effort than the published one (experiment of ours)
batch ~/redock_pb25_gpu_sd25 "GPU search_depth=25" \
    --dock-engine vina-gpu --vina-gpu-bin "$GPUBIN" --gpu-search-depth 25
batch ~/redock_pb25_gpu_sd50 "GPU search_depth=50" \
    --dock-engine vina-gpu --vina-gpu-bin "$GPUBIN" --gpu-search-depth 50

# 2) CPU with today's code (same flags as the one of 11/11)
batch ~/redock_pb25_cpu20261120 "CPU code 2026-11-20"

# --------------------------------------------------------------------------- #
# PoseBusters and comparisons                                                  #
# --------------------------------------------------------------------------- #
for V in ~/redock_pb25_gpu_sd25 ~/redock_pb25_gpu_sd50 ~/redock_pb25_cpu20261120
do
    cp -f ~/redock_pb25/sys/plan_estratos.csv "$V/sys/" 2>/dev/null
    echo "[chain] $(date) PoseBusters on $V"
    bash ~/redock_pb/run_pb.sh "$V/sys" > "$V/pb_bust.out" 2>&1
    echo "[chain] bust rc=$? ($V)"
done

mkdir -p "$DEST"
conda activate pbval
AN=$VAL/redock_posebusters/f144/analyse_pb.py
python3 "$AN" --exclude 1GPK,1OF6 --output "$DEST/RESUMEN_F144.txt" \
    ~/redock_pb25/sys ~/redock_pb25_gpu/sys ~/redock_pb25_gpu_sd25/sys \
    ~/redock_pb25_gpu_sd50/sys ~/redock_pb25_cpu20261120/sys \
    > "$DEST/analisis.log" 2>&1
echo "[chain] analyse_pb rc=$?"

CMP=~/redock_pb/compare_cpu_gpu.py
{
  echo "######## 1) the effect of the EFFORT of the GPU engine (ours)"
  echo "### published GPU (heuristic) against GPU search_depth=25"
  python3 "$CMP" ~/redock_pb25_gpu/sys ~/redock_pb25_gpu_sd25/sys
  echo; echo "### published GPU (heuristic) against GPU search_depth=50"
  python3 "$CMP" ~/redock_pb25_gpu/sys ~/redock_pb25_gpu_sd50/sys
  echo; echo "######## 2) GPU with more effort against CPU (publishable preset)"
  echo "### CPU 11/11 against GPU sd=50"
  python3 "$CMP" ~/redock_pb25/sys ~/redock_pb25_gpu_sd50/sys
  echo; echo "######## 3) how much was the CODE and not the engine"
  echo "### CPU 11/11 against CPU 20/11 (same flags, different version)"
  python3 "$CMP" ~/redock_pb25/sys ~/redock_pb25_cpu20261120/sys
  echo; echo "### CPU 20/11 against published GPU (the clean pair: same code)"
  python3 "$CMP" ~/redock_pb25_cpu20261120/sys ~/redock_pb25_gpu/sys
  echo; echo "### CPU 20/11 against GPU sd=50"
  python3 "$CMP" ~/redock_pb25_cpu20261120/sys ~/redock_pb25_gpu_sd50/sys
} > "$DEST/comparaciones_pareadas.txt" 2>&1
echo "[chain] comparisons rc=$?"

{
  echo "F194 in the GPU batches of this chain:"
  for V in ~/redock_pb25_gpu_sd25 ~/redock_pb25_gpu_sd50; do
    echo "  $V: $(grep -rl CL_OUT_OF_HOST_MEMORY $V/sys/*/logs/ 2>/dev/null | wc -l)"\
         "logs with CL_OUT_OF_HOST_MEMORY of $(ls $V/sys/*/logs/*.log 2>/dev/null | wc -l)"
  done
} > "$DEST/f194_censo.txt" 2>&1

for V in ~/redock_pb25_gpu_sd25 ~/redock_pb25_gpu_sd50 ~/redock_pb25_cpu20261120
do
    N=$(basename "$V")
    mkdir -p "$DEST/$N"
    cp -f "$V"/progreso.txt "$V"/sys/pb_top1.csv "$V"/sys/pb_best.csv \
          "$V"/sys/pb_export.log "$DEST/$N/" 2>/dev/null
done
cp -f ~/redock_pb/job_chain_20261120.sh "$CMP" "$DEST/" 2>/dev/null

echo "[chain] FINISHED $(date) rc=0  -> $DEST"
