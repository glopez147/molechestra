#!/bin/bash
# Common heating + equilibration of 1DZ8 with topology A (Shahrokh DIOXY), CPU sander.MPI x4.
# heat.in / eq1-5.in are molechestra md-inputs' files, unchanged except ig (rep1 seeds of
# run_replicas.sh: heat 11111, eq1-5 61112..61116), exactly as run_replicas.sh substitutes it.
set -u
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"
declare -A IG=([heat]=11111 [eq1]=61112 [eq2]=61113 [eq3]=61114 [eq4]=61115 [eq5]=61116)
prev=common/mini3.rst
for s in heat eq1 eq2 eq3 eq4 eq5; do
  if [ -s common/$s.rst ] && grep -q "A V E R A G E S   O V E R" common/$s.out 2>/dev/null; then
    echo "skip $s (done)"; prev=common/$s.rst; continue
  fi
  sed "s/IG_PLACEHOLDER/${IG[$s]}/" w_A/$s.in > common/$s.in
  echo "$(date +%F_%T) start $s ig=${IG[$s]}"
  mpirun -np 4 sander.MPI -O -i common/$s.in -o common/$s.out -p A/SYS.prmtop \
    -c $prev -r common/$s.rst -ref A/SYS.inpcrd -x common/$s.nc -inf common/$s.mdinfo
  rc=$?
  if [ $rc -ne 0 ]; then echo "rc=$rc"; exit $rc; fi
  grep -q "A V E R A G E S   O V E R" common/$s.out || { echo "$s incomplete"; echo "rc=3"; exit 3; }
  prev=common/$s.rst
done
echo "$(date +%F_%T) done"
echo "rc=0"
