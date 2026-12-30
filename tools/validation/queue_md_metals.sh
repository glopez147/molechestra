#!/usr/bin/env bash
# ==========================================================================
# MD of 1CLL (Ca), 1CA2 (Zn) and 4AZU (Cu) on the lab server (PROJECT.md §14.3: "today they only
# get as far as validate"). Adapted from the 3ZDN modes queue script in
# ~/pruebas_mdprep/. Prmtops regenerated on 2026-11-11 with --ion-model 126 and
# the F111 salt; HMR (dt 4 fs), ntwprt auto, 3 replicas x 50 ns in 5 segments
# of 10 ns (molechestra md-inputs). When each system finishes: molechestra analyze
# (RMSD/RMSF/PCA/cluster/hbonds/contacts) and metal_first_shell.py
# (metal-ligand distances of the mmCIF 'metalc' records; analyze does not have it).
#
# It first waits for the ions-in-water queue to finish (iones_agua/iones.pid):
# they are small boxes and run FIRST so as not to split the GPU between the two.
#
# Launch:  (setsid nohup bash cola_md_metales.sh > cola_md_metales.out 2>&1 < /dev/null &)
#          (the remote copy on the lab server keeps its old name, cola_md_metales.sh)
# Status:  cat md_metales.status ; tail -f md_metales.log
# Stop:    kill $(cat md_metales.pid)   (and the child pmemd.cuda by PID)
# RESUMABLE: mini and each 10 ns segment are skipped if already done.
# ==========================================================================
set -uo pipefail
unset AMBERHOME PYTHONPATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export OMP_NUM_THREADS=4 LC_ALL=C
V="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111"
M=$V/md_metales
cd $M
ST=$M/md_metales.status
echo $$ > $M/md_metales.pid
say () { echo "[$(date -Is)] $*" | tee -a "$ST"; }

# 1) wait for the ions queue (if still alive)
IP=$(cat $V/iones_agua/iones.pid 2>/dev/null || echo 0)
if [ "$IP" != 0 ] && grep -q cola_iones /proc/$IP/cmdline 2>/dev/null; then
  say "waiting for the ions-in-water queue (PID $IP)"
  while grep -q cola_iones /proc/$IP/cmdline 2>/dev/null; do sleep 120; done
  say "ions queue finished"
fi
# 2) GPU with no compute processes from other users (2 checks in a row)
n_on_gpu () { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true; }
free=0
while [ "$free" -lt 2 ]; do
  if [ "$(n_on_gpu)" -eq 0 ]; then free=$((free + 1)); else free=0; fi
  [ "$free" -lt 2 ] && sleep 120
done
say "GPU free: starting. engines: $(command -v pmemd.cuda) | mini1: $(command -v pmemd)"

SIS=(s_1CLL_ca:1CLL s_1CA2_zn:1CA2 s_4AZU_cu:4AZU)
T0=$(date +%s)
for i in "${!SIS[@]}"; do
  s=${SIS[$i]%%:*}; cif=${SIS[$i]##*:}
  S=$M/$s
  t0=$(date +%s)
  say "($((i + 1))/${#SIS[@]}) starting $s"
  bash $S/run_replicas.sh $S >> $M/md_metales.log 2>&1
  rc=$?
  say "($((i + 1))/${#SIS[@]}) $s MD rc=$rc in $(( ($(date +%s) - t0) / 60 )) min"
  if [ $rc -eq 0 ] && [ -f $S/rep3/md.005.rst ]; then
    for r in 1 2 3; do
      say "   $s rep$r: $(grep -h 'ns/day' $S/rep$r/md.00*.out | tail -1 | tr -s ' ')"
    done
    (cd ~/mdprep && python -m molechestra analyze -o $S --stride 5) > $M/analyze_$s.log 2>&1
    say "   $s analyze rc=$?"
    python $M/metal_first_shell.py $S $M/$cif.cif --stride 5 > $M/metal_$s.log 2>&1
    say "   $s metal_first_shell rc=$?"
  fi
done
say "END. $(( ($(date +%s) - T0) / 3600 )) h in total."
echo "rc=0"
