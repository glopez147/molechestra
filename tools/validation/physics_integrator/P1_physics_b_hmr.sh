#!/usr/bin/env bash
# fisica_integrador (b): 1CRN+ethanol WITH HMR (--hmr), dt 4 fs, 3 replicas x 20 ns, with the
# run_replicas.sh written by molechestra (mini -> heat -> eq1..5 -> md). GPU (P1 queue).
set -u
W="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica_integrador"
unset CONDA_PREFIX
set +u; source $HOME/amber26/amber.sh; set -u || { echo "rc=2"; exit 2; }
cd $W/con_hmr || { echo "rc=2"; exit 2; }
bash run_replicas.sh > run_replicas.log 2>&1; rc=$?
for i in 1 2 3; do [ -s rep$i/md.rst ] || { echo "missing rep$i/md.rst"; rc=9; }; done
echo "rc=$rc"; exit $rc
