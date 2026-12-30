#!/usr/bin/env bash
# 4AZU MCPB: metal_primera_esfera with the F185 fix + shell in the equilibration restarts.
# metal_primera_esfera_f185.py is the remote copy with that fix (it keeps its old name there).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
export OMP_NUM_THREADS=1 LC_ALL=C
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
S=$M/s_4AZU_cu_mcpb; O=$S/analysis/metal
cd $M || { echo rc=2; exit 2; }
nice -n 10 python $M/metal_primera_esfera_f185.py $S $M/4AZU.cif --stride 5 > $M/metal_s_4AZU_cu_mcpb_f185.log 2>&1
RC=$?
echo "metal_primera_esfera rc=$RC"
if [ $RC -eq 0 ]; then
  { echo "parm $S/SYS.prmtop"
    for k in 1 2 3; do
      echo "clear trajin"
      for e in heat eq1 eq2 eq3 eq4 eq5; do [ -f $S/rep$k/$e.rst ] && echo "trajin $S/rep$k/$e.rst"; done
      grep "^distance d[0-9]*h*_rep1 " $O/metal.in | awk -v k=$k -v o=$O '{print "distance " $2 "_eq" k " " $3 " " $4 " out " o "/eq_rep" k ".dat"}'
      echo "distance sd_eq$k @CU :121@SD out $O/eq_debiles_rep$k.dat"
      echo "distance o45_eq$k @CU :45@O out $O/eq_debiles_rep$k.dat"
      echo "run"; echo "clear actions"
    done; echo quit; } > $O/eq.in
  nice -n 10 cpptraj -i $O/eq.in > $O/eq.log 2>&1; r=$?; grep -q Error $O/eq.log && r=9
  echo "eq rc=$r"; [ $r -ne 0 ] && RC=$r
fi
echo "rc=$RC"
