#!/bin/bash
# F625 branches (design after the revisor-cientifico review of 2026-12-09):
#  - 3 origins = frames 34, 67, 100 of the common eq5 trajectory (topology A), fresh
#    Maxwell velocities at 300 K (ntx=1, irest=0, tempi=300) so every arm is treated alike;
#  - per origin r, three arms of 150 ps: A_r (topology A, ig_r), B_r (topology B, ig_r) and
#    the PLACEBO P_r (topology A, ig_r + 500). B_r - A_r is the effect, P_r - A_r is the noise of
#    exactly the same paired design with identical topology (self-calibrated floor).
#  - md.in = molechestra's production input; changed ONLY in nstlim, ntx/irest/tempi, write
#    frequencies (500 steps = 1 ps) and ig. The NSTEPS variable of chain.sh is ignored on purpose.
set -u
NST=75000
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"
declare -A IG=([1]=11112 [2]=22223 [3]=33334)
declare -A FR=([1]=34 [2]=67 [3]=100)
mkdir -p br/origins
for rep in 1 2 3; do
  o=br/origins/o$rep.rst
  if [ ! -s $o ]; then
    printf "parm A/SYS.prmtop\ntrajin common/eq5.nc %s %s\ntrajout %s restart\nrun\n" \
      ${FR[$rep]} ${FR[$rep]} $o > br/origins/o$rep.in
    cpptraj -i br/origins/o$rep.in > br/origins/o$rep.log 2>&1
    [ -s $o ] || { echo "origin $rep not written"; echo "rc=6"; exit 6; }
  fi
done
for rep in 1 2 3; do
  for arm in A B P; do
    d=br/$arm$rep
    mkdir -p $d
    if grep -q "A V E R A G E S   O V E R" $d/prod.out 2>/dev/null; then echo "skip $d"; continue; fi
    ig=${IG[$rep]}; top=A
    [ $arm = P ] && ig=$(( ig + 500 ))
    [ $arm = B ] && top=B
    sed -e "s/nstlim=500000/nstlim=$NST/" \
        -e "s/ntpr=1000, ntwr=1000, ntwx=1000, ntwe=1000/ntpr=500, ntwr=500, ntwx=500, ntwe=500/" \
        -e "s/imin=0, ntx=5,/imin=0, ntx=1,/" -e "s/irest=1,/irest=0, tempi=300.0,/" \
        -e "s/IG_PLACEHOLDER/$ig/" w_A/md.in > $d/prod.in
    for k in "nstlim=$NST" "ig=$ig" "ntwx=500" "ntx=1" "irest=0" "tempi=300.0"; do
      grep -q "$k" $d/prod.in || { echo "prod.in substitution failed ($k)"; echo "rc=6"; exit 6; }
    done
    echo "$(date +%F_%T) start $d top=$top ig=$ig origin=eq5 frame ${FR[$rep]}"
    mpirun -np 4 sander.MPI -O -i $d/prod.in -o $d/prod.out -p $top/SYS.prmtop \
      -c br/origins/o$rep.rst -r $d/prod.rst -x $d/prod.nc -inf $d/prod.mdinfo
    rc=$?
    if [ $rc -ne 0 ]; then echo "rc=$rc"; exit $rc; fi
    grep -q "A V E R A G E S   O V E R" $d/prod.out || { echo "$d incomplete"; echo "rc=3"; exit 3; }
    bash ana.sh $arm $rep
  done
done
echo "$(date +%F_%T) branches done"
