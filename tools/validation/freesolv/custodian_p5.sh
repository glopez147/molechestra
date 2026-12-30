#!/usr/bin/env bash
# Watcher of batch_cpu.sh (P5): every 30 min it notes in lote_cpu.status whether it is still alive, the
# verdict of the control and how many jobs are OK/failed. Ends when batch_cpu.sh ends (copies its rc=).
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/freesolv"; P=$1; E=$B/lote_cpu.status
cd $B || exit 1
while kill -0 $P 2>/dev/null; do
  ok=$(grep -lx 0 lote_cpu/rc/* 2>/dev/null | wc -l); fa=$(grep -Lx 0 lote_cpu/rc/* 2>/dev/null | wc -l)
  echo "[$(date -Is)] alive pid=$P | control: $(grep VEREDICTO validacion_cpu500/VEREDICTO.txt 2>/dev/null || echo "running ($(grep -c '^lambda_' validacion_cpu500/mobley_1636752.fe.log)/20 windows)") | jobs OK=$ok failed=$fa of 114$( [ -f lote_cpu/ABORTAR ] && echo ' ABORTED')" >> $E
  sleep 1800
done
echo "[$(date -Is)] batch_cpu.sh finished: $(tail -1 lote_cpu.out)" >> $E
echo "rc=0"
