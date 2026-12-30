#!/usr/bin/env bash
# GPU queue of the lab server, P5 (FreeSolv). Per molecule (order of seleccion.tsv): classic AM1-BCC (bcc, the FreeSolv model), low priority,
# 20 windows x (150 ps of equilibration + PROD_PS of production), GROMACS 2026.3 (env gmxval,
# OpenCL; see F136 in fe_molecule.sh) with -nb gpu / -pme auto, 4 threads. Wall-time cap: 24 h; if it runs out, exits with rc=0 and
# RESUMEN_PARCIAL.txt: copying it to pendientes/ again carries on where it stopped (resumable).
# F135: exits with rc!=0 if any molecule fails, and stops at once if the first 3 it tries
# fail without a single success (systematic failure: GPU not detected, env, paths).
set -u
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/freesolv"; S=$B/scripts; PROD_PS=500
cd $B || exit 1
grep -q "VEREDICTO: OK" validacion/VEREDICTO.txt 2>/dev/null || { echo "protocol NOT validated: not running"; exit 3; }
export GMXNB=gpu   # without a GPU (OpenCL) mdrun fails at once instead of dragging on for 40 h on CPU
nok=0; nfail=0; capped=0
MAXE=$(( $(date +%s) + 24*3600 ))
for id in $(tail -n +2 seleccion.tsv | cut -f1); do
  for j in bcc; do
    d=fe/$j/$id; [ -s $d/dG.json ] && continue
    [ -s $d/topol.top ] || { echo "not built: $d"; nfail=$((nfail + 1)); continue; }
    bash $S/fe_molecule.sh $d $PROD_PS 4 $MAXE > $d.fe.log 2>&1; rc=$?
    echo "$(date -Is) $j $id rc=$rc $(grep -o '"dG_hid": [-0-9.]*' $d/dG.json 2>/dev/null)"
    if [ $rc -eq 0 ]; then nok=$((nok + 1)); elif [ $rc -ne 99 ]; then nfail=$((nfail + 1)); tail -3 $d.fe.log; fi
    [ $nok -eq 0 ] && [ $nfail -ge 3 ] && { echo "SYSTEMATIC FAILURE: $nfail failures in a row without successes, stopping"; break 2; }
    [ $rc -eq 99 ] && { capped=1; echo "24 h cap reached: re-queue this .sh to carry on"; break 2; }
  done
done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate fesolv
if [ $capped -eq 1 ]; then python $S/analysis.py $B; rc=$?; else python $S/analysis.py $B --require bcc; rc=$?; fi
echo "molecules OK=$nok failed=$nfail capped=$capped"
[ $rc -eq 0 ] && [ $nfail -gt 0 ] && rc=1
echo "rc=$rc"; exit $rc
