#!/usr/bin/env bash
# F793: the orientation benchmark through the input molechestra really gives PPM3.
# Arms over every entry of entries.tsv (input rotation seed 42):
#   A  run_entry.py, OPM residue names (the F745 path), pre-fix code
#   B  run_mdprep_names.py, complex_tleap.pdb with AMBER names, pre-fix code
#   C  run_mdprep_names.py, complex_tleap.pdb, fixed code (library names)
#   D  as C, with complex.pdb (first residue not renumbered)
#   E  as C, without the atoms molechestra's stages added (rebuilt side chains,
#      OXT): only OPM's atoms, fixed code (control)
#   F  as E, pre-fix code: E vs F is the residue names alone on OPM's atoms
# ARMS selects which ones run (default: all, in this order), e.g. ARMS="E F".
# Launch detached:
#   setsid nohup bash tools/run_names.sh > run_names.log 2>&1 < /dev/null &
# The log ends with "rc=<code>".
# Layout under BENCH (default: the directory above this script):
#   mdprep_old/  git archive of the pre-fix commit
#   mdprep_new/  git archive of the fixed commit
#   tools/       this script, run_entry.py, run_mdprep_names.py, entries.tsv
set -uo pipefail
BENCH=${BENCH:-$(cd "$(dirname "$0")/.." && pwd)}
JOBS=${JOBS:-10}
CONDA_SH=${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate molechestra
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1
cd "$BENCH" || exit 1
echo "start $(date -Is) jobs=$JOBS host_cpus=$(nproc --all)"
python -c "from importlib.metadata import version; print('packmol-memgen', version('packmol_memgen'))" || true
command -v immers
ids() { grep -v '^#' tools/entries.tsv | tail -n +2 | cut -f2; }
rc=0
arm() {  # arm NAME CODE_DIR SCRIPT [EXTRA...]
  local name=$1 code=$2 script=$3; shift 3
  echo "arm $name start $(date -Is) code=$code script=$script extra=$*"
  mkdir -p "$name"
  ids | PYTHONPATH="$BENCH/$code" xargs -P "$JOBS" -I{} \
      python "tools/$script" {} "$name" "$@"
  local r=$?
  [ "$r" -ne 0 ] && rc=$r
  echo "arm $name end $(date -Is) rc=$r result.json=$(ls "$name"/*/result.json 2>/dev/null | wc -l)"
}
ARMS=${ARMS:-A B C D E F}
for a in $ARMS; do
  case $a in
    A) arm results_A_pdbnames mdprep_old run_entry.py --seeds 42 ;;
    B) arm results_B_mdprep_prefix mdprep_old run_mdprep_names.py ;;
    C) arm results_C_mdprep_fixed mdprep_new run_mdprep_names.py ;;
    D) arm results_D_fixed_norenumber mdprep_new run_mdprep_names.py \
         --no-renumber ;;
    E) arm results_E_fixed_opm_atoms mdprep_new run_mdprep_names.py \
         --only-input-atoms ;;
    F) arm results_F_prefix_opm_atoms mdprep_old run_mdprep_names.py \
         --only-input-atoms ;;
    *) echo "unknown arm $a"; rc=2 ;;
  esac
done
echo "end $(date -Is)"
echo "rc=$rc"
