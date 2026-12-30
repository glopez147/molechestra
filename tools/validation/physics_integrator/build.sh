#!/usr/bin/env bash
# fisica_integrador: builds 1CRN+ethanol without and with --hmr (base command of cli_battery.sh), CPU <=4 cores.
set -u
VAL="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111"
W=$VAL/fisica_integrador
F=$VAL/fisica
source ~/anaconda3/etc/profile.d/conda.sh && conda activate molechestra || { echo rc=2; exit 2; }
export PYTHONPATH=$HOME/mdprep OMP_NUM_THREADS=4 LC_ALL=C
cd "$W" || exit 2
mdp() { taskset -c 4-7 python3 -m molechestra "$@"; }
ARGS=(--structure "$F/entrada/1CRN.cif" --no-cofactor --smiles CCO --center-on xyz
      --center-xyz 9,10,7 --box 20,20,20 --dock-preset screen --am1bcc)
RC=0
for pair in sin_hmr: con_hmr:--hmr; do
  d=${pair%%:*}; fl=${pair#*:}
  rm -rf "$d" "lib_$d"; cp -r "$F/lib_m250" "lib_$d"
  mdp all -o "$d" "${ARGS[@]}" --params-dir "$W/lib_$d" $fl > "$d.log" 2>&1 \
    && mdp md-inputs -o "$d" --replicas 3 --prod-ns 20 >> "$d.log" 2>&1
  r=$?; echo "$d rc=$r"; [ $r -ne 0 ] && RC=1
done
md5sum sin_hmr/SYS.inpcrd con_hmr/SYS.inpcrd sin_hmr/SYS.prmtop con_hmr/SYS.prmtop
echo rc=$RC
