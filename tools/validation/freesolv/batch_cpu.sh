#!/usr/bin/env bash
# P5 (FreeSolv) on the lab server CPU, OUTSIDE the GPU queue (F136: the OpenCL GROMACS of the gmxval env did
# not see the GPU; the CPU does not compete with the queue and the protocol was already validated on
# CPU, VEREDICTO.txt).
#  1) Control: methanol (mobley_1636752) with the FreeSolv parameters (GAFF 1 + AM1-BCC, already built
#     in validacion/) at PROD_PS ps per window with NJ*NT threads; verdict.py against the FreeSolv
#     computed value. If it is not OK, it does not go on (rc=4).
#  2) Batch: NJ parallel jobs of NT threads (bench_cpu.sh, 2026-11-13: 1x8 = 81 ns/day,
#     2x4 = 110 in total, 4x2 = 156 in total with 5875 atoms). Order: per molecule RESP and ABCG2,
#     then all the AM1-BCC ones. Resumable (a molecule with dG.json is skipped).
#  F135: stops if the first 3 finished jobs fail without a single success, and exits with rc!=0 if
#  any failed or if any charge set is missing a molecule (analysis.py --require).
# Launch detached:  setsid nohup bash scripts/batch_cpu.sh > lote_cpu.out 2>&1 < /dev/null &
set -u
B=${P5_BASE:-${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/freesolv}; S=${P5_SCRIPTS:-$B/scripts}  # P5_*: only for check_batch_cpu.sh
PROD_PS=${PROD_PS:-500}; NJ=${NJ:-4}; NT=${NT:-2}; JUEGOS=${JUEGOS:-"resp abcg2 bcc"}
cd $B || exit 1
source ~/anaconda3/etc/profile.d/conda.sh
grep -q "VEREDICTO: OK" validacion/VEREDICTO.txt 2>/dev/null || { echo "protocol NOT validated: not running"; echo "rc=3"; exit 3; }
unset GMXNB; export GMXDEV=cpu
echo "start $(date -Is) PROD_PS=$PROD_PS NJ=$NJ NT=$NT JUEGOS=$JUEGOS"

# 1) control
C=validacion_cpu$PROD_PS; CID=mobley_1636752
if ! grep -q "VEREDICTO: OK" $C/VEREDICTO.txt 2>/dev/null; then
  mkdir -p $C/$CID
  cp validacion/$CID/conf.gro validacion/$CID/topol.top $C/$CID/ || { echo "rc=1"; exit 1; }
  t0=$(date +%s)
  bash $S/fe_molecule.sh $C/$CID $PROD_PS $((NJ * NT)) > $C/$CID.fe.log 2>&1 \
    || { echo "control $CID failed: $(tail -3 $C/$CID.fe.log)"; echo "rc=4"; exit 4; }
  echo "control $CID took $(( ($(date +%s) - t0) / 60 )) min"
  set +u; conda activate fesolv; set -u
  python $S/verdict.py $C $CID > $C/VEREDICTO.txt; rv=$?; cat $C/VEREDICTO.txt
  [ $rv -eq 0 ] || { echo "control FAILS against FreeSolv: not launching the batch"; echo "rc=4"; exit 4; }
fi

# 2) batch (the ABORTAR marker file name is kept: it is state on disk)
R=$B/lote_cpu; mkdir -p $R/rc; rm -f $R/ABORTAR
run_one() {  # charge_set id
  local j=$1 id=$2 d=fe/$1/$2 rc nok nfail
  [ -s $d/dG.json ] && return 0
  [ -f $R/ABORTAR ] && return 0
  if [ -s $d/topol.top ]; then
    bash $S/fe_molecule.sh $d $PROD_PS $NT > $d.fe.log 2>&1; rc=$?
  else echo "not built: $d"; rc=2; fi
  echo $rc > $R/rc/${j}_$id
  echo "$(date -Is) $j $id rc=$rc $(grep -o '"dG_hid": [-0-9.]*' $d/dG.json 2>/dev/null)"
  nok=$(grep -lx 0 $R/rc/* 2>/dev/null | wc -l); nfail=$(grep -Lx 0 $R/rc/* 2>/dev/null | wc -l)
  if [ "$nok" -eq 0 ] && [ "$nfail" -ge 3 ]; then
    echo "SYSTEMATIC FAILURE: $nfail failures without successes, stopping"; touch $R/ABORTAR; fi
  return 0
}
export -f run_one; export B S R PROD_PS NT GMXDEV
rm -f $R/rc/*
{ for id in $(tail -n +2 seleccion.tsv | cut -f1); do
    for j in $JUEGOS; do [ $j != bcc ] && echo "$j $id"; done; done
  case " $JUEGOS " in *" bcc "*) for id in $(tail -n +2 seleccion.tsv | cut -f1); do echo "bcc $id"; done;; esac
} | xargs -P $NJ -L 1 bash -c 'run_one "$@"' _

nok=$(grep -lx 0 $R/rc/* 2>/dev/null | wc -l); nfail=$(grep -Lx 0 $R/rc/* 2>/dev/null | wc -l)
set +u; conda activate fesolv; set -u
python $S/analysis.py $B --require "$(echo $JUEGOS | tr ' ' ,)"; rc=$?
echo "end $(date -Is): jobs OK=$nok failed=$nfail$( [ -f $R/ABORTAR ] && echo ' (ABORTED)')"
[ $rc -eq 0 ] && [ $nfail -gt 0 ] && rc=1
echo "rc=$rc"; exit $rc
