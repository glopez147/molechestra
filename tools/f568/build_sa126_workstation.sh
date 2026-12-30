#!/bin/bash
# F568 option (b) on the shared workstation: BUILD only (molechestra all, up to md-inputs) of the SA system with
# 126 PC/CHL (101:25 // 59:30:30) and the protein orientation of the F568 SA system frozen
# (input mmCIF rigidly moved onto its complex_tleapin_EMBED.pdb, --membrane-orient preoriented).
# Same flags as chain_gpustation.sh step 5b (the sys_sa_lo12 branch: --membrane-lip-offset 1.2).
# Usage: setsid nohup bash build.sh > build.log 2>&1 < /dev/null &   (log ends in rc=)
set -u
B=$HOME/f568_sa126
SA=$B/sys_sa126
CIF=$B/input/1afo_embed_frame.cif
MEMB="POPC:CHL1//POPC:POPE:POPS"
CNT="101:25//59:30:30"
RUNFLAGS="--replicas 3 --prod-ns 100 --chunk-ns 25 --membrane-eq-ns 100 --ntwx 5000"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
source $HOME/mdprep_stack/miniforge3/etc/profile.d/conda.sh; conda activate molechestra
source $HOME/amber26/amber.sh
export PYTHONPATH=$B/code
export OMP_NUM_THREADS=4
step() { echo; echo "=== $* ($(date '+%F %T'))"; }
fail() { echo "FAILED: $1"; echo "rc=$2"; exit "$2"; }
cd "$B" || fail "no $B" 2
echo "code: $(cat $B/code/.git_head); cif md5 $(md5sum < $CIF)"

step "5a. packmol-memgen --lipnum (F396): numpy import (same patch as chain_gpustation.sh)"
M=$(python3 -c "import packmol_memgen, os; print(os.path.join(os.path.dirname(packmol_memgen.__file__), 'main.py'))")
OK=$(python3 -c "from molechestra.membrane import lipnum_supported; print(lipnum_supported()[0])")
if [ "$OK" != "True" ]; then
  echo "before: $(md5sum $M)"
  sed -i '0,/^import math$/s//import math\nimport numpy as np  # F396 way out (b), F568 campaign/' $M
  echo "after:  $(md5sum $M)"
  OK=$(python3 -c "from molechestra.membrane import lipnum_supported; print(lipnum_supported()[0])")
  [ "$OK" = "True" ] || fail "lipnum still unsupported" 14
else
  echo "lipnum already supported: $(md5sum $M)"
fi

step "5b. SA126 system: molechestra all ($CNT, preoriented)"
python3 -m molechestra all -o $SA --structure $CIF --chains A,B --no-cofactor --no-ligand \
  --membrane $MEMB --membrane-count $CNT --membrane-orient preoriented \
  --membrane-nloop 200 --membrane-lip-offset 1.2 $RUNFLAGS || fail "molechestra all SA126" 15
step "done"
echo "rc=0"
