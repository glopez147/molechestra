#!/usr/bin/env bash
# Orientation benchmark (F745): every entry of entries.tsv, JOBS at a time,
# one core each (pymemembed with cpus=1 as molechestra runs it; numba/BLAS pinned
# to one thread). Launch detached:
#   setsid nohup bash tools/run_all.sh > run_all.log 2>&1 < /dev/null &
# The log ends with "rc=<code>".
# Layout under BENCH (default: the directory above this script):
#   molechestra/   git archive of the molechestra commit under test (PYTHONPATH)
#   tools/    this script, run_entry.py, entries.tsv
#   results/  one directory per entry, result.json in each
set -uo pipefail
BENCH=${BENCH:-$(cd "$(dirname "$0")/.." && pwd)}
JOBS=${JOBS:-12}
# OUT/EXTRA: a repeat with other arguments, e.g. OUT=results_inseed43
# EXTRA="--input-seed 43 --seeds 42" (start-orientation check, F745)
OUT=${OUT:-results}
EXTRA=${EXTRA:-}
CONDA_SH=${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate molechestra
export PYTHONPATH="$BENCH/molechestra"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1
cd "$BENCH" || exit 1
mkdir -p "$OUT"
echo "start $(date -Is) out=$OUT extra=$EXTRA jobs=$JOBS host_cpus=$(nproc --all)"
python -c "from importlib.metadata import version; print('packmol-memgen', version('packmol_memgen'))" || true
command -v immers
grep -v '^#' tools/entries.tsv | tail -n +2 | cut -f2 \
  | xargs -P "$JOBS" -I{} python tools/run_entry.py {} "$OUT" $EXTRA
rc=$?
n_res=$(ls "$OUT"/*/result.json 2>/dev/null | wc -l)
echo "result.json written: $n_res (errors, if any, are recorded inside)"
echo "end $(date -Is)"
echo "rc=$rc"
