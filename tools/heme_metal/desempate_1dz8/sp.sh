#!/bin/bash
# Single points on IDENTICAL coordinates with topology A and topology B.
# sp.sh TRAJ TAG : sander.MPI x4, imin=5 (reread every frame), maxcyc=1/ncyc=0 = energy of the
# frame as given, PME cut 9.0 as in md.in. Only charges differ between A and B, so
# dU = U_B - U_A is purely electrostatic (EEL + 1-4 EEL).
set -u
traj=$1; tag=$2
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"
mkdir -p sp
cat > sp/sp.in <<EOF
single point per frame (imin=5)
 &cntrl
  imin=5, maxcyc=1, ncyc=0, ntb=1, cut=9.0, ntpr=1, ntx=1, ioutfm=1, ntwx=0,
 &end
EOF
for arm in A B; do
  mpirun -np 4 sander.MPI -O -i sp/sp.in -o sp/${tag}_$arm.out -p $arm/SYS.prmtop \
    -c common/mini3.rst -y $traj -r sp/${tag}_$arm.rst -inf sp/${tag}_$arm.mdinfo
  rc=$?
  [ $rc -ne 0 ] && { echo "rc=$rc"; exit $rc; }
done
if [ "$tag" = eq5 ]; then
  # box check: the last frame of eq5.nc is the step-50000 snapshot; its EEL from the MD log
  # must equal the imin=5 EEL of that frame if sander used the box of each frame.
  { echo "MD log, step 50000:"; grep -A4 "NSTEP =    50000" common/eq5.out | grep -m1 "EEL"
    echo "imin=5, last frame (A):"; grep -A8 "FINAL RESULTS" sp/eq5_A.out | grep "EEL" | grep -v "1-4" | tail -1; } > sp/boxcheck.txt
fi
echo "rc=0"
