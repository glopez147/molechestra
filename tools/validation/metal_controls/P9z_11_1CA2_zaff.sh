#!/usr/bin/env bash
# Control B of 1CA2 (PROJECT 12.16): BONDED Zn with ZAFF centre 6 (His3 + H2O,
# units HD4 A94, HD5 A96, HE2 A119, WT1, ZN6; Peters et al. 2010 JCTC 6:2935,
# parameterised from 1CA2 itself: positive control of the protocol, not an independent
# validation). H2O and not OH- so that A (P10) and B have the same species in the
# site. Same recipe as P0_1CA2_f114 (3 x 50 ns, HMR 4 fs, 150 mM salt) with
# --keep-waters site (only the Zn water goes in, as WT1) and --ntwprt off. The
# probe stays in pose 1 (the docking sees WT1; 3.93 A from the Zn water).
# Prepared and validated on 13/11 with the wt/metales code (src_metales).
# At the end: analyze, metal_primera_esfera (Zn-O of WT1, F155) and the extra WAT
# waters at <= 2.4 A from the Zn (ZAFF N/O cutoff in metalsites.py).
set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate molechestra; source ~/amber26/amber.sh; set -u
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
export PYTHONPATH=$M/src_metales OMP_NUM_THREADS=2 LC_ALL=C
cd $M   # python -m puts the cwd first on sys.path: so that it does not pick up ~/mdprep
S=$M/s_1CA2_zn_zaff
ZN='@ZN'
rc=0
echo "[$(date -Is)] MD $(basename $S)"
bash $S/run_replicas.sh $S >> $M/md_$(basename $S).log 2>&1
r=$?; echo "[$(date -Is)] MD rc=$r"; [ $r -ne 0 ] && rc=$r
for k in 1 2 3; do
  echo "   rep$k: $(grep -h 'ns/day' $S/rep$k/md.0*.out 2>/dev/null | tail -1 | tr -s ' ')"
done
if [ $rc -eq 0 ]; then
  python -m molechestra analyze -o $S --stride 5 > $M/analyze_$(basename $S).log 2>&1
  r=$?; echo "analyze rc=$r"; [ $r -ne 0 ] && rc=$r
  # src_metales is a frozen snapshot of the wt/metales code: there the script still has its old name
  python $M/src_metales/tools/validation/metal_primera_esfera.py $S $M/1CA2.cif \
    --stride 5 > $M/metal_$(basename $S).log 2>&1
  r=$?; echo "metal_primera_esfera rc=$r"; [ $r -ne 0 ] && rc=$r
  O=$S/analysis/metal; mkdir -p $O
  {
    echo "parm $S/SYS.prmtop"
    for k in 1 2 3; do
      echo "clear trajin"
      for t in $S/rep$k/md.0*.nc; do echo "trajin $t 1 last 5"; done
      echo "autoimage"
      echo "watershell $ZN $O/aguas_zn_rep$k.dat lower 2.4 upper 3.4 :WAT"
      echo "run"; echo "clear actions"
    done
    echo "quit"
  } > $O/aguas_zn.in
  cpptraj -i $O/aguas_zn.in > $O/aguas_zn.log 2>&1
  r=$?; grep -q Error $O/aguas_zn.log && r=9
  echo "waters_zn rc=$r"; [ $r -ne 0 ] && rc=$r
  # the site in the equilibration restarts (in f114 it broke in eq2-eq4):
  # the same pairs as metal_primera_esfera, over heat and eq1..eq5
  {
    echo "parm $S/SYS.prmtop"
    for k in 1 2 3; do
      echo "clear trajin"
      for e in heat eq1 eq2 eq3 eq4 eq5; do
        [ -f $S/rep$k/$e.rst ] && echo "trajin $S/rep$k/$e.rst"
      done
      grep "^distance d[0-9]*_rep1 " $O/metal.in | awk -v k=$k -v o=$O         '{print "distance " $2 "_eq" k " " $3 " " $4 " out " o "/eq_rep" k ".dat"}'
      echo "run"; echo "clear actions"
    done
    echo "quit"
  } > $O/eq.in
  cpptraj -i $O/eq.in > $O/eq.log 2>&1
  r=$?; grep -q Error $O/eq.log && r=9
  echo "site_in_eq rc=$r"; [ $r -ne 0 ] && rc=$r
fi
echo "rc=$rc"
exit $rc
