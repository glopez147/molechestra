#!/usr/bin/env bash
# F341: ESP of the harvested fe3s4-red MCPB run redone with C-PCM (eps 4.0 of
# Carvalho & Swart 2014, and PCMSolver's water as a bracket) on the same
# geometry and grid, then MCPB's own two-stage RESP (same resp1.in/resp2.in,
# same commands as pymsmt/mcpb/resp_fitting.py).
#
#   setsid nohup bash run_f341_pcm.sh RUN_DIR OUT_DIR CODE_DIR > log 2>&1 < /dev/null &
#
# RUN_DIR: the `molechestra mcpb` run (read only). CODE_DIR: a checkout whose
# `molechestra/` package and tools/fes_mcpb/f341_pcm_esp.py are used.
# Threads: F341_THREADS (default 10). F341_PYTHON: interpreter for the Psi4
# step (default: `python` of molechestra-qm); the ddx_* variants (F516) need one
# where `pyddx` imports, e.g. a venv with --system-site-packages over it.
# F341_CONDA_SH: conda.sh to source (default ~/miniconda3; the shared workstation keeps the
# molechestra envs in ~/mdprep_stack/miniforge3).
#
# Exit status: the last `rc=` it prints (F732: it used to exit 0 always, so a
# variant killed by the OOM killer, rc=137, left `step ... rc=0` in a chain).
set -u
# F740: `readlink -f` prints nothing when the parent does not exist, and an
# empty OUT sent the QM output to the cwd (the RESP fit failed hours later).
# Create OUT_DIR first and stop here if any path does not resolve.
# (Same bug was also logged as F731 by the F680 (e) harvest; this fix covers it.)
[ $# -eq 3 ] || { echo "usage: run_f341_pcm.sh RUN_DIR OUT_DIR CODE_DIR" >&2; exit 2; }
mkdir -p -- "$2" || { echo "F740: cannot create OUT_DIR '$2'" >&2; exit 2; }
RUN=$(readlink -f "$1"); OUT=$(readlink -f "$2"); CODE=$(readlink -f "$3")
[ -n "$OUT" ] && [ -d "$OUT" ] || { echo "F740: OUT_DIR '$2' does not resolve to a directory" >&2; exit 2; }
[ -n "$RUN" ] && [ -d "$RUN" ] || { echo "F740: RUN_DIR '$1' is not a directory" >&2; exit 2; }
[ -n "$CODE" ] && [ -d "$CODE" ] || { echo "F740: CODE_DIR '$3' is not a directory" >&2; exit 2; }
VARIANTS=${F341_VARIANTS:-"gas eps4 water"}
source "${F341_CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
rc=0

fit() {   # fit NAME ESPFILE
  local d="$OUT/$1/resp"
  mkdir -p "$d" && cd "$d" || return 1
  cp "$RUN/resp1.in" "$RUN/resp2.in" .
  resp -O -i resp1.in -o resp1.out -p resp1.pch -t resp1.chg \
       -e "$2" -s resp1_calc.esp || return 1
  resp -O -i resp2.in -o resp2.out -p resp2.pch -q resp1.chg \
       -t resp2.chg -e "$2" -s resp2_calc.esp || return 1
  test -s resp2.chg
}

for v in $VARIANTS; do
  echo "=== $v $(date)"
  conda activate molechestra-qm
  PYTHONPATH="$CODE" OMP_NUM_THREADS=${F341_THREADS:-10} \
    ${F341_PYTHON:-python} "$CODE/tools/fes_mcpb/f341_pcm_esp.py" "$RUN" "$OUT" "$v"
  r=$?; echo "psi4 $v rc=$r"
  conda deactivate
  if [ $r -ne 0 ]; then rc=$r; continue; fi
  conda activate molechestra
  fit "$v" "$OUT/$v/site.esp"; r=$?; echo "resp $v rc=$r"
  conda deactivate
  [ $r -ne 0 ] && rc=$r
done

# control of the fit itself: MCPB's own ESP file must give MCPB's charges
conda activate molechestra
fit orig "$RUN/SITE_large_mk.esp"; r=$?; echo "resp orig rc=$r"
[ $r -ne 0 ] && rc=$r
cmp -s "$OUT/orig/resp/resp2.chg" "$RUN/resp2.chg" \
  && echo "control: resp2.chg reproduced byte for byte" \
  || { echo "control: resp2.chg DIFFERS from the run"; [ $rc -eq 0 ] && rc=1; }
echo "rc=$rc"
exit $rc
