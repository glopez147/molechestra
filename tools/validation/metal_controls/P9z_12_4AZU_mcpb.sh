#!/usr/bin/env bash
# Control of 4AZU (PROJECT 12.16): BONDED Cu2+ with MCPB.py + Psi4 (B3LYP/6-31G*,
# UKS doublet, optimised small model, Seminario, RESP ChgModB). With 12-6 the
# shell contracted (Cu-S 1.82 vs 2.27 A). Same recipe as s_4AZU_cu (chain A,
# His46/His117 HIE, Cys112 CYM, CCO probe, 3 x 50 ns, HMR 4 fs, ntwprt auto).
# The bonded first shell is His46 ND1, Cys112 SG, His117 ND1 (MCPB cutoff
# 2.8 A): Met121 SD and Gly45 O stay NOT bonded and are measured separately.
# QM on the GPU station (13/11), MD in this queue. Queued by enqueue_4azu_mcpb.sh.
set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate molechestra; source ~/amber26/amber.sh; set -u
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
export PYTHONPATH=$M/src_metales OMP_NUM_THREADS=2 LC_ALL=C
cd $M   # python -m puts the cwd first on sys.path: so that it does not pick up ~/mdprep
S=$M/s_4AZU_cu_mcpb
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
  python $M/src_metales/tools/validation/metal_primera_esfera.py $S $M/4AZU.cif \
    --stride 5 > $M/metal_$(basename $S).log 2>&1
  r=$?; echo "metal_primera_esfera rc=$r"; [ $r -ne 0 ] && rc=$r
  O=$S/analysis/metal; mkdir -p $O
  # weak NON-bonded ligands (prmtop residues = PDB numbering in
  # chain A of 4AZU; enqueue_4azu_mcpb.sh checks it)
  {
    echo "parm $S/SYS.prmtop"
    echo "parmstrip !@1-$(grep -o 'ntwprt=[0-9]*' $S/md.in | head -1 | cut -d= -f2)"
    for k in 1 2 3; do
      echo "clear trajin"
      for t in $S/rep$k/md.0*.nc; do echo "trajin $t 1 last 5"; done
      echo "distance sd_rep$k @CU :121@SD out $O/debiles_rep$k.dat"
      echo "distance o45_rep$k @CU :45@O out $O/debiles_rep$k.dat"
      echo "run"; echo "clear actions"
    done
    echo "quit"
  } > $O/debiles.in
  cpptraj -i $O/debiles.in > $O/debiles.log 2>&1
  r=$?; grep -q Error $O/debiles.log && r=9
  echo "weak_ligands rc=$r"; [ $r -ne 0 ] && rc=$r
  # the shell in the equilibration restarts
  {
    echo "parm $S/SYS.prmtop"
    for k in 1 2 3; do
      echo "clear trajin"
      for e in heat eq1 eq2 eq3 eq4 eq5; do
        [ -f $S/rep$k/$e.rst ] && echo "trajin $S/rep$k/$e.rst"
      done
      grep "^distance d[0-9]*_rep1 " $O/metal.in | awk -v k=$k -v o=$O '{print "distance " $2 "_eq" k " " $3 " " $4 " out " o "/eq_rep" k ".dat"}'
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
