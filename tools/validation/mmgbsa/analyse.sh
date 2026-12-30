#!/usr/bin/env bash
# P6 - CPU analysis: MM/GBSA per replica + RMSD, and RESUMEN.txt with the
# ranking statistics. It launches itself (the last GPU job calls it) or
# by hand:  (setsid nohup bash analyse.sh > analizar.out 2>&1 < /dev/null &)
#
# With flock: two invocations do not step on each other (MMPBSA.py leaves
# intermediates and neither parmed nor ante-MMPBSA.py overwrite, so two runs in
# the same folder abort the second one).
#
# Usage: analyse.sh [names...]   (no arguments: all the ready ones)
set -uo pipefail
unset AMBERHOME PYTHONPATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export OMP_NUM_THREADS=4 LC_ALL=C
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/mmgbsa"
cd "$BASE" || exit 2
ST=$BASE/analisis.status
say () { echo "[$(date -Is)] $*" | tee -a "$ST"; }

exec 9>"$BASE/.analizar.lock"
flock 9 || { say "another instance holds the lock"; exit 3; }

if [ $# -gt 0 ]; then
  NAMES=("$@")
else
  mapfile -t NAMES < <(awk -F'\t' '$4=="rc_prep=0"{print $1}' "$BASE/poses.tsv")
fi

say "analysis of ${#NAMES[@]} complexes"
for N in "${NAMES[@]}"; do
  S=$BASE/sys/$N
  # without finished production there is nothing to average
  if [ ! -f "$S/rep5/md.rst" ] && [ ! -f "$S/rep5/md.001.rst" ]; then
    say "  $N: no rep5/md.rst -> skipped"
    continue
  fi
  t0=$(date +%s)
  (cd ~/mdprep && python -m molechestra analyze -o "$S" \
      --analyses mmgbsa --mmgbsa-interval 10) > "$BASE/logs/analyze_$N.log" 2>&1
  say "  $N mmgbsa rc=$? in $(( ($(date +%s) - t0) / 60 )) min"
  (cd ~/mdprep && python -m molechestra analyze -o "$S" \
      --analyses rmsd) >> "$BASE/logs/analyze_$N.log" 2>&1
  say "  $N rmsd rc=$?"
done

python3 "$BASE/summary_p6.py" "$BASE" > "$BASE/logs/resumen.log" 2>&1
say "RESUMEN.txt rc=$?"
echo "rc=0"
