#!/usr/bin/env bash
# P7 (NMR), job for the single GPU queue of the lab server (cola_gpu/pendientes/).
# Runs the 3 replicas x 100 ns (HMR, 20 ns segments, molechestra's run_replicas.sh,
# resumable) of ubiquitin and GB3 and, at the end, the NMR analysis, which
# leaves rmn/RESUMEN.txt. Self-contained; ends with exit $rc.
set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate molechestra; source ~/amber26/amber.sh; set -u
export PYTHONPATH= OMP_NUM_THREADS=2 LC_ALL=C
R="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/rmn"
cd $R
rc=0
for s in s_1UBQ s_2OED; do
  echo "[$(date -Is)] MD $s"
  bash $R/$s/run_replicas.sh $R/$s >> $R/md_$s.log 2>&1
  r=$?; echo "[$(date -Is)] MD $s rc=$r"; [ $r -ne 0 ] && rc=$r
  for k in 1 2 3; do
    echo "   rep$k: $(grep -h 'ns/day' $R/$s/rep$k/md.0*.out 2>/dev/null | tail -1 | tr -s ' ')"
  done
done
{
  echo "P7 NMR - summary generated $(date -Is) by analyse_nmr.py (see LEEME.md)"
  echo "Experiment: ubiquitin 3J Wang&Bax 1996 (SI T3), S2 BMRB 6470; GB3 3J Vogeli DiB 2015."
  echo "Static controls (crystal structure, no MD):"
  for k in wangbax1996_xray vogeli2007; do
    taskset -c 0,1 python $R/analyse_nmr.py control --pdb $R/1UBQ.pdb --exp $R/datos/ubq_3j_hnha.tsv --karplus $k
  done
  taskset -c 0,1 python $R/analyse_nmr.py control --pdb $R/2OED.pdb --exp $R/datos/gb3_3j_hnha.tsv --karplus vogeli2007
  echo
  taskset -c 0,1 python $R/analyse_nmr.py system --dir $R/s_1UBQ --name ubiquitina \
      --j-exp $R/datos/ubq_3j_hnha.tsv --s2-exp $R/datos/ubq_s2.tsv --fit-res 1-70
  echo
  taskset -c 0,1 python $R/analyse_nmr.py system --dir $R/s_2OED --name GB3 \
      --j-exp $R/datos/gb3_3j_hnha.tsv --fit-res 1-56
} > $R/RESUMEN.txt 2>&1
r=$?; echo "[$(date -Is)] analysis rc=$r"; [ $r -ne 0 ] && rc=$r
echo "rc=$rc"
exit $rc
