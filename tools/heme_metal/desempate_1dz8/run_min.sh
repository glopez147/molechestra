#!/bin/bash
# Common minimisation of 1DZ8 (topology A = Shahrokh DIOXY) on CPU, sander.MPI x4.
# Inputs are the ones molechestra md-inputs wrote (w_A/mini1-3.in), unchanged.
set -u
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"   # sander.MPI/mpirun from the conda env
mkdir -p common
prev=A/SYS.inpcrd
for s in mini1 mini2 mini3; do
  echo "$(date +%F_%T) start $s"
  mpirun -np 4 sander.MPI -O -i w_A/$s.in -o common/$s.out -p A/SYS.prmtop \
    -c $prev -r common/$s.rst -ref A/SYS.inpcrd -inf common/$s.mdinfo
  rc=$?
  if [ $rc -ne 0 ]; then echo "rc=$rc"; exit $rc; fi
  grep -q "FINAL RESULTS" common/$s.out || { echo "no FINAL RESULTS in $s"; echo "rc=3"; exit 3; }
  prev=common/$s.rst
done
echo "$(date +%F_%T) done"
echo "rc=0"
