#!/bin/bash
# F625 chain: waits for the common equilibration, then
#  1) single points A vs B on mini3 and on the eq5 frames (A ensemble)
#  2) paired branches A/B x 3 replicas, 200 ps each (sander.MPI x4, sequential)
#  3) single points on A1 and B1 frames (both ensembles)
#  4) statistics -> RESULT.txt
set -u
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"
while ! grep -q "^rc=" run_eq.log; do sleep 60; done
grep -q "^rc=0" run_eq.log || { echo "eq failed"; echo "rc=4"; exit 4; }
mkdir -p sp
[ -s sp/mini3.nc ] || cpptraj -p A/SYS.prmtop -y common/mini3.rst -x sp/mini3.nc > sp_mini3_conv.log 2>&1
bash sp.sh sp/mini3.nc mini3 || { echo "rc=7"; exit 7; }
bash sp.sh common/eq5.nc eq5 || { echo "rc=7"; exit 7; }
python du.py mini3 eq5 | tee RESULT_sp_early.txt
NSTEPS=100000 bash run_branches.sh || { echo "branches failed"; echo "rc=8"; exit 8; }
for t in A1 B1 A2 B2 A3 B3; do grep -q "^rc=0" <(bash ana.sh ${t:0:1} ${t:1:1}) || echo "ana $t failed"; done
bash sp.sh br/A1/prod.nc A1 && bash sp.sh br/B1/prod.nc B1
{ python du.py mini3 eq5 A1 B1; echo; python stats.py 20; } > RESULT.txt 2>&1
cat RESULT.txt
echo "$(date +%F_%T) done"
echo "rc=0"
