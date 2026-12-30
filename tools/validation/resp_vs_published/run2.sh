#!/usr/bin/env bash
# Relaunched 2026-11-11: (0) repro of the crystallographic-H bug (no QM),
# (1) NADP+ in 3BCJ and 2J8T (in 4LBS the sqm AM1 SCF did not converge),
# (2) FADH- on the crystalline FAD of 3DK9 (the geometry of the published .lib
# has H27-H31 at 0.66 A and O2-O4 at 2.06 A). Psi4 12 threads, own library.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
B=~/pruebas_mdprep/resp_vs_publicados_20261111
cd "$B" || exit 1
export MOLECHESTRA_PARAMS_DIR=$B/lib
COMMON="--params-dir $B/lib --refresh-params --resp-cores 12"
failures=0
sep () { python -m molechestra separate --structure cif/$2.cif --chains A --cofactor-resname $3 \
         --cofactor-chains A --ignore-het -o sys/$1 > sys/$1.separate.log 2>&1; }

echo "=== repro crystallographic H (1VYR FMN) $(date -Is)"
sep repro_1VYR 1VYR FMN && python scripts/repro_h_crystal.py param -o sys/repro_1VYR \
    --structure cif/1VYR.cif --cofactor-resname FMN 2>&1 | tail -2 | tee bug_h_cristal_1VYR.txt

for x in "NAP_3BCJ 3BCJ" "NAP_2J8T 2J8T"; do
    set -- $x; n=$1; d=sys/$n
    echo "=== $n $(date -Is)"
    sep $n $2 NAP || { echo "separate FAILED ($n)"; failures=$((failures+1)); continue; }
    /usr/bin/time -f "time $n: wall %e s, user %U s, sys %S s" \
        python scripts/param_cof.py param -o $d --structure cif/$2.cif \
        --cofactor-resname NAP $COMMON > $d.param.log 2>&1
    rc=$?
    grep -h "SCF done" $d/logs/mdprep_paramcof_*.log | tail -1
    grep -h "No convergence" $d/sqm.out | head -1
    grep "^time" $d.param.log; echo "rc_$n=$rc"
    [ $rc -eq 0 ] || failures=$((failures+1))
done

n=FDH_3DK9; d=sys/$n
echo "=== $n $(date -Is)"
if sep $n 3DK9 FAD; then
    /usr/bin/time -f "time $n: wall %e s, user %U s, sys %S s" \
        python scripts/param_fadh_crystal.py -- param -o $d --structure cif/3DK9.cif \
        --cofactor-resname FAD $COMMON > $d.param.log 2>&1
    rc=$?
    grep -h "FADH-:\|SCF done\|level reached" $d.param.log $d/logs/*.log | tail -3
    grep "^time" $d.param.log; echo "rc_$n=$rc"
    [ $rc -eq 0 ] || failures=$((failures+1))
else echo "separate FAILED ($n)"; failures=$((failures+1)); fi
echo "=== end $(date -Is)"
echo "rc=$failures"
