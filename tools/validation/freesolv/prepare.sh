#!/usr/bin/env bash
# Lab server CPU: builds the boxes of the 38 molecules x 3 charge sets (tleap+parmed, seconds
# each) and then runs the protocol validation (validate_protocol.sh).
set -u
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/freesolv"; S=$B/scripts
cd $B || exit 1
source ~/anaconda3/etc/profile.d/conda.sh
until conda activate fesolv 2>/dev/null && python -c "import alchemlyb,pymbar,parmed" 2>/dev/null; do
  grep -q "^rc=" crear_env_fesolv.out 2>/dev/null && ! grep -q "^rc=0" crear_env_fesolv.out && { echo "fesolv env failed"; echo "rc=1"; exit 1; }
  sleep 60; done
failures=0
for j in resp abcg2 bcc; do
  tail -n +2 seleccion.tsv | cut -f1 | while read id; do
    d=fe/$j/$id
    [ -s $d/topol.top ] && continue
    mkdir -p fe/$j; bash $S/build.sh sys_$j/$id/MOL.mol2 sys_$j/$id/MOL.frcmod gaff2 $d > $d.armar.log 2>&1 \
      || echo "BUILD FAILED $j $id"
  done
done
echo "built: $(ls fe/*/*/topol.top 2>/dev/null | wc -l) / 114  $(date -Is)"
bash $S/validate_protocol.sh
echo "rc=0"
