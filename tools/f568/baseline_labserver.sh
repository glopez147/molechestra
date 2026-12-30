#!/bin/bash
# F568 baseline on the lab server (ANALISIS F568): the asymmetric 1AFO system as packmol-memgen
# counts it today (--membrane-ratio 4:1//2:1:1, --membrane-lip-offset 1.2, nloop 200,
# the recipe of sys_lo12n200), rebuilt from the `tleap` stage so that its salt follows
# F569 (counterions + round(0.150 * waters / 55.5) NaCl pairs, as the SA system of
# chain_gpustation.sh), and run with the same long protocol: 100 ns bilayer eq stage +
# 100 ns production, 1 replica. Gives the long-run area of the current recipe and A_p.
# The stages before tleap are copied from sys_lo12n200 (same inputs).
# Usage (detached): setsid nohup bash baseline_labserver.sh > baseline.log 2>&1 < /dev/null &
set -u
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/f568"
SRC=$B/sys_lo12n200
SYS=$B/sys_base_f569
T=$HOME/mdprep/tools/f568
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PYTHONPATH=$HOME/mdprep
export OMP_NUM_THREADS=4
step() { echo; echo "=== $* ($(date '+%F %T'))"; }
fail() { echo "FAILED: $1"; echo "rc=$2"; exit "$2"; }
cd "$B" || fail "no $B" 2
echo "code: $(cd $HOME/mdprep && cat .git_head 2>/dev/null)"

step "copy the stages before tleap from sys_lo12n200"
if [ ! -s $SYS/SYS.prmtop ]; then
  rm -rf $SYS && mkdir -p $SYS || fail "mkdir" 3
  # no -p: the NTFS of the lab server does not keep times (cp then returns != 0)
  ( cd $SRC && cp state.json input.cif complex.pdb complex_tleap.pdb center.json \
      cof_chains.json site_check.json protein*.pdb protein.pqr protein.log $SYS/ ) || fail "copy" 3
fi
step "tleap (F569 salt) .. md inputs (molechestra): 1 replica, eq 100 ns + 100 ns"
python3 -m molechestra all --from tleap -o $SYS --structure $B/1afo.cif --chains A,B \
  --no-cofactor --no-ligand --membrane POPC:CHL1//POPC:POPE:POPS --membrane-ratio 4:1//2:1:1 \
  --membrane-lip-offset 1.2 --membrane-nloop 200 --replicas 1 --prod-ns 100 --chunk-ns 25 \
  --membrane-eq-ns 100 --ntwx 5000 || fail "molechestra all --from tleap" 3
python3 -c "import json; d=json.load(open('$SYS/salt_placement.json')); print('waters', d['n_waters'], 'pairs', d['pairs'], 'seed', d['seed'])"
grep -H "salt_conc_mM\|net_charge" $SYS/validation.json
grep -H "nstlim\|ntwx" $SYS/eq6.in $SYS/md.in
step "MD (pmemd.cuda)"
python3 -m molechestra run -o $SYS --systems $SYS --engine pmemd.cuda || fail "run" 4
step "analyze"
python3 -m molechestra analyze -o $SYS || fail "analyze" 5
step "A_p: eq stage and production"
python3 $T/protein_area.py $SYS/SYS.prmtop $B/ap_base_eq6 $(ls $SYS/rep1/eq6*.nc) || fail "ap eq6" 6
python3 $T/protein_area.py $SYS/SYS.prmtop $B/ap_base_md $(ls $SYS/rep1/md.[0-9][0-9][0-9].nc) || fail "ap md" 7
step "done"
echo "rc=0"
