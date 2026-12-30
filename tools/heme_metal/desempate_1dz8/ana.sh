#!/bin/bash
# ana.sh ARM REP  -> observables of branch ARM (A|B) replica REP with cpptraj.
# Observables fixed BEFORE looking at any trajectory (F625 proposal; the 1-2/1-3 terms
# Fe-O1, O1-O2, Fe-O1-O2, Fe-SG, Fe-N4 are NEGATIVE CONTROLS: excluded from the
# electrostatics by construction and set by the same bonded terms in A and B):
#   Fe-O1, O1-O2, Fe-O1-O2, Fe-SG, Fe to N4 centroid, O2..Thr252 OG1, O1..Thr252 OG1,
#   SG..H of Leu348/Gly349/Gln350 (PDB 358-360), waters within 3.5 A of O1/O2,
#   heavy-atom RMSD of the pocket (residues within 8 A of Fe in mini3, FIXED list) vs mini3.
set -u
arm=$1; rep=$2
cd ~/scratch_1dz8 || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PATH="$CONDA_PREFIX/bin:$PATH"
d=br/$arm$rep
POCKET=$(cat pocket_mask.txt)
cat > $d/ana.in <<EOF
parm A/SYS.prmtop
trajin $d/prod.nc
reference common/mini3.rst [ref]
distance dFeO1 :405@FE :405@O1 out $d/obs.dat
distance dO1O2 :405@O1 :405@O2 out $d/obs.dat
angle aFeO1O2 :405@FE :405@O1 :405@O2 out $d/obs.dat
distance dFeSG :405@FE :347@SG out $d/obs.dat
distance dFeN4 :405@FE :405@NA,NB,NC,ND out $d/obs.dat
distance dO2T252 :405@O2 :242@OG1 out $d/obs.dat
distance dO1T252 :405@O1 :242@OG1 out $d/obs.dat
distance dSGH348 :347@SG :348@H out $d/obs.dat
distance dSGH349 :347@SG :349@H out $d/obs.dat
distance dSGH350 :347@SG :350@H out $d/obs.dat
dihedral xNAFeO1O2 :405@NA :405@FE :405@O1 :405@O2 out $d/obs.dat range360
distance dO2HG1T252 :405@O2 :242@HG1 out $d/obs.dat
distance dO1HG1T252 :405@O1 :242@HG1 out $d/obs.dat
distance dO2D251 :405@O2 :241@OD1,OD2 out $d/obs.dat
distance dPropA_R289 :405@O1A,O2A :289@CZ out $d/obs.dat
distance dPropD_R102 :405@O1D,O2D :102@CZ out $d/obs.dat
distance dPropD_H345 :405@O1D,O2D :345@ND1 out $d/obs.dat
watershell :405@O1,O2 lower 3.5 upper 5.0 out $d/obs.dat
rms rmsPocket ref [ref] $POCKET out $d/obs.dat
run
EOF
cpptraj -i $d/ana.in > $d/ana.log 2>&1
rc=$?
grep -qiE "no atoms selected|does not select|0 atoms" $d/ana.log && { echo "empty mask"; rc=5; }
grep -qi "error" $d/ana.log && { echo "cpptraj reported an error"; rc=5; }
echo "rc=$rc"
