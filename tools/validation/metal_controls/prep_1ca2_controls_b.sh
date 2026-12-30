#!/usr/bin/env bash
# Second pass of the 1CA2 controls (follows prep_1ca2_controls.sh):
# 1) A (aguasitio): pose 1 of ethanol (the same as in s_1CA2_zn_f114) falls
#    1.61 A from the O of the Zn water and 'assemble' discarded it (F58): the control
#    ended up the same as the original. The docking receptor does not carry the
#    conserved waters. Re-entered through placepose with pose 3 (4.18 A from the water,
#    4.50 A from the Zn; pose 1 of ZAFF, which does see WT1, is at 3.93/4.49 A).
# 2) A and B: md-inputs with --ntwprt off, so that the Zn water (WAT in A) and
#    the surrounding water stay in the trajectory (scientific review 13/11).
unset AMBERHOME
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
export PYTHONPATH=$M/src_metales OMP_NUM_THREADS=4 LC_ALL=C
T=~/regen_tmp_metales
rc=0
s=s_1CA2_zn_aguasitio
echo "[$(date -Is)] === $s --from placepose --use-pose 3"
taskset -c 0-3 python -m molechestra all -o $T/$s --from placepose --to validate \
  --use-pose 3 >> $M/prep_$s.log 2>&1
r=$?; echo "[$(date -Is)] $s all rc=$r"; [ $r -ne 0 ] && exit $r
grep -c "WAT W8001" $T/$s/complex.pdb
rm -rf $M/$s
cp -r $T/$s $M/$s 2>/dev/null
for s in s_1CA2_zn_aguasitio s_1CA2_zn_zaff; do
  taskset -c 0-3 python -m molechestra md-inputs -o $M/$s --hmr --ntwprt off \
    --chunk-ns 10 --prod-ns 50 --replicas 3 >> $M/prep_$s.log 2>&1
  r=$?; echo "[$(date -Is)] $s md-inputs rc=$r"; [ $r -ne 0 ] && rc=$r
  grep -c ntwprt $M/$s/md.in
  taskset -c 0-3 python -m molechestra validate -o $M/$s >> $M/prep_$s.log 2>&1
  r=$?; echo "[$(date -Is)] $s validate (NTFS) rc=$r"; [ $r -ne 0 ] && rc=$r
done
echo "rc=$rc"
