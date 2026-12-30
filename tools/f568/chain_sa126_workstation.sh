#!/bin/bash
# F568 option (b) on the shared workstation (ANALISIS "F568, harvest of the SA system", project decision 17/12):
# the SA system iterated once with the self-consistent count 126 PC/CHL (101:25 for 4:1) // 59:30:30,
# protein orientation FROZEN at the one of the F568 SA system (input mmCIF rigidly moved onto its
# complex_tleapin_EMBED.pdb with freeze_orientation.py; --membrane-orient preoriented; no PPM3/MEMEMBED).
# Protocol = chain_gpustation.sh steps 5b-5d (same flags; only --membrane-count and the orientation change):
#   wait for build.sh (already launched; log build.log) -> pre-MD checks (abort without MD if any fails)
#   -> GPU free -> molechestra run (3 replicas, eq6 100 ns, 4 x 25 ns) -> analyze -> protein_area per replica.
# Usage (detached): setsid nohup bash chain.sh > chain.log 2>&1 < /dev/null &   The log ends in rc=.
set -u
B=$HOME/f568_sa126
SA=$B/sys_sa126
T=$B/code/tools/f568
EMBED=$B/from_gpustation/sys_sa_lo12/complex_tleapin_EMBED.pdb
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
source $HOME/mdprep_stack/miniforge3/etc/profile.d/conda.sh; conda activate molechestra
source $HOME/amber26/amber.sh
export PYTHONPATH=$B/code
export OMP_NUM_THREADS=4
step() { echo; echo "=== $* ($(date '+%F %T'))"; }
fail() { echo "FAILED: $1"; echo "rc=$2"; exit "$2"; }
cd "$B" || fail "no $B" 2
echo "code: $(cat $B/code/.git_head)  pid $$"

step "5b. wait for build.sh (build.log rc=)"
until grep -q "^rc=" $B/build.log 2>/dev/null; do
  pgrep -u "$USER" -f "bash build.sh" >/dev/null || { sleep 5; grep -q "^rc=" $B/build.log || fail "build.sh died without rc=" 15; }
  sleep 60
done
tail -n 1 $B/build.log | grep -q "^rc=0" || fail "build ($(tail -n 1 $B/build.log))" 15
grep -E "tleap:|validate:" $B/build.log | tail -n 15

step "pre-MD checks (counts per leaflet, orientation vs SA EMBED, termini, charge)"
python3 $B/tools/check_sa126.py $SA $EMBED $B/tools || fail "pre-MD checks" 20
python3 $B/tools/freeze_orientation.py check $EMBED $SA/bilayer.pdb
python3 $T/nterm_side.py $SA/bilayer.pdb

step "GPU check"
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  echo "GPU busy $(date '+%T'): $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"; sleep 300
done
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader

step "5c. SA126 system: MD (3 replicas)"
python3 -m molechestra run -o $SA --systems $SA --engine pmemd.cuda || fail "run SA126" 16
step "5d. SA126 system: analyze + A_p per replica"
python3 -m molechestra analyze -o $SA || fail "analyze SA126" 17
for r in $SA/rep*; do
  python3 $T/protein_area.py $SA/SYS.prmtop $B/ap_sa126_$(basename $r) $(ls $r/md.[0-9][0-9][0-9].nc) \
    || fail "protein_area $(basename $r)" 18
done
step "done"
echo "rc=0"
