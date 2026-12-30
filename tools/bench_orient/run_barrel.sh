#!/usr/bin/env bash
# F746, secondary experiment: the BB stratum of entries.tsv again, with
# pymemembed's beta-barrel potential (barrel=True; packmol-memgen --barrel),
# which molechestra never passes. PPM3 skipped. Same layout and env as run_all.sh.
#   setsid nohup bash tools/run_barrel.sh > run_barrel.log 2>&1 < /dev/null &
set -uo pipefail
BENCH=${BENCH:-$(cd "$(dirname "$0")/.." && pwd)}
JOBS=${JOBS:-12}
CONDA_SH=${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate molechestra
export PYTHONPATH="$BENCH/molechestra"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1
cd "$BENCH" || exit 1
mkdir -p results_barrel
echo "start $(date -Is) jobs=$JOBS host_cpus=$(nproc --all)"
grep -v '^#' tools/entries.tsv | awk -F'\t' '$1 == "BB" {print $2}' \
  | xargs -P "$JOBS" -I{} python tools/run_entry.py {} results_barrel \
      --barrel --skip-ppm3
rc=$?
echo "result.json written: $(ls results_barrel/*/result.json 2>/dev/null | wc -l)"
echo "end $(date -Is)"
echo "rc=$rc"
