#!/usr/bin/env bash
# Task 3 (reproducibility) + base build for tasks 1 and 2, on the lab server, CPU, <=4 cores.
set -u
# on / (ext4): on the lab server's NTFS molechestra fails with EPERM (shutil copymode/copystat)
V=$HOME/pruebas_mdprep/val20261111_fisica
NT="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate molechestra || { echo rc=2; exit 2; }
export PYTHONPATH=$HOME/mdprep OMP_NUM_THREADS=4 OPENMM_CPU_THREADS=4 LC_ALL=C
cd "$V" || exit 2
mdp() { taskset -c 0-3 python3 -m molechestra "$@"; }
ARGS=(--structure "$V/entrada/1CRN.cif" --no-cofactor --smiles CCO --center-on xyz
      --center-xyz 9,10,7 --box 20,20,20 --dock-preset screen --am1bcc)
RC=0
# rep_lib / rep_lib2: with the library entries copied from the GPU station (like the GPU station base)
# rep_fresh: empty library -> ETKDG(42) + antechamber/sqm from scratch
[ -d lib_m250 ] || cp -r "$NT/entrada" "$NT/lib_m250" "$NT/m250_base" .
rm -rf lib_rep lib_rep2 lib_fresh;cp -r lib_m250 lib_rep; cp -r lib_m250 lib_rep2; mkdir -p lib_fresh
for par in rep_lib:lib_rep rep_lib2:lib_rep2 rep_fresh:lib_fresh; do
  d=${par%%:*}; lib=$V/${par#*:}
  rm -rf "$d"
  mdp all -o "$d" "${ARGS[@]}" --params-dir "$lib" > "$d.log" 2>&1 \
    && mdp md-inputs -o "$d" --replicas 1 >> "$d.log" 2>&1
  r=$?; echo "$d rc=$r"; [ $r -ne 0 ] && RC=1
done
mdp env -o rep_lib > env.log 2>&1; echo "env rc=$?"
mdp export -o rep_lib --format openmm > exp_openmm.log 2>&1; echo "export openmm rc=$?"
mdp export -o rep_lib --format gromacs > exp_gromacs.log 2>&1; echo "export gromacs rc=$?"
echo rc=$RC
