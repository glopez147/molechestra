#!/usr/bin/env bash
# molechestra's RESP HF/6-31G(d) for the cofactors with published charges
# (PROJECT.md 14.3). Psi4 on CPU, 12 threads at most, its OWN library
# (does not touch the shared one). Usage: bash run.sh  (launch detached)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
B=~/pruebas_mdprep/resp_vs_publicados_20261111
cd "$B" || exit 1
export MOLECHESTRA_PARAMS_DIR=$B/lib
NCORES=12
PUB=~/Escritorio/mdprep/molechestra/cofactors/published
COMMON="--params-dir $B/lib --refresh-params --resp-cores $NCORES"
failures=0

crystal () {   # name cif resname
    local n=$1 cif=$2 res=$3 d=sys/$1
    echo "=== $n ($cif, $res) $(date -Is)"
    python -m molechestra separate --structure cif/$cif.cif --chains A \
        --cofactor-resname $res --cofactor-chains A --ignore-het -o $d > $d.separate.log 2>&1 \
        || { echo "separate FAILED ($n)"; failures=$((failures+1)); return; }
    local t0=$(date +%s)
    /usr/bin/time -f "time $n: wall %e s, user %U s, sys %S s, maxRSS %M kB" \
        python scripts/param_cof.py param -o $d --structure cif/$cif.cif \
        --cofactor-resname $res $COMMON > $d.param.log 2>&1
    local rc=$?
    tail -3 $d.param.log
    grep -h "RESP charges\|resp: .*SCF\|fallback\|could not" $d/logs/mdprep_paramcof_*.log | tail -3
    echo "rc_$n=$rc  ($(( $(date +%s) - t0 )) s)"
    [ $rc -eq 0 ] || failures=$((failures+1))
}

crystal FMN_2XOD 2XOD FMN
crystal NAD_1ZJZ 1ZJZ NAD
crystal NAI_1ZJY 1ZJY NAI
crystal NAP_4LBS 4LBS NAP

# FADH-: geometry and set of H of the published .lib, formal charge -3 (32 H)
echo "=== FDH_lib $(date -Is)"
d=sys/FDH_lib
t0=$(date +%s)
/usr/bin/time -f "time FDH_lib: wall %e s, user %U s, sys %S s, maxRSS %M kB" \
    python scripts/param_from_lib.py $PUB/fadh-stuchebrukhov/FADH-.lib FAD FDH -3 \
    -- param -o $d $COMMON > $d.param.log 2>&1
rc=$?
tail -3 $d.param.log
echo "rc_FDH_lib=$rc  ($(( $(date +%s) - t0 )) s)"
[ $rc -eq 0 ] || failures=$((failures+1))

echo "=== end $(date -Is)"
echo "rc=$failures"
