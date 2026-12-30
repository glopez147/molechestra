#!/usr/bin/env bash
# Control A of 1CA2 again, after F383 (PROJECT 12.16): the same prepared system as
# s_1CA2_zn_aguasitio (12-6 Zn with --keep-ions, --keep-waters site: HOH 263; built on
# 13/11 with src_metales), but md-inputs regenerated with the current code, so the O of
# the crystal water is restrained with the solute in mini/heat/eq (F383), and
# --ntwprt off so that the water stays in the trajectory. Only the topology and the
# coordinates are reused (prmtop, inpcrd, complex.pdb...): no run of the old system.
# Runs on the lab server with ~/mdprep synced to the commit that carries this script.
# Prints the restraint mask of heat.in: it has to name the crystal water.
set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate molechestra; set -u
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
OLD=$M/s_1CA2_zn_aguasitio
S=$M/s_1CA2_zn_aguasitio_f383
export PYTHONPATH=$HOME/mdprep OMP_NUM_THREADS=4 LC_ALL=C
cd $M   # python -m puts the cwd first on sys.path
[ -e "$S" ] && { echo "$S already exists"; echo "rc=1"; exit 1; }
mkdir -p "$S"
# everything of the prepared system except the runs, their analysis and old inputs
( cd "$OLD" && tar --exclude='./rep*' --exclude='./analysis' --exclude='./mini*' \
    --exclude='./mden' --exclude='./*.in' --exclude='./run_replicas.sh' -cf - . ) \
  | ( cd "$S" && tar -m --no-same-permissions -xf - )
rc=0
taskset -c 0-3 python -m molechestra md-inputs -o "$S" --hmr --ntwprt off \
  --chunk-ns 10 --prod-ns 50 --replicas 3 > $M/prep_$(basename $S).log 2>&1
r=$?; echo "md-inputs rc=$r"; [ $r -ne 0 ] && rc=$r
taskset -c 0-3 python -m molechestra validate -o "$S" >> $M/prep_$(basename $S).log 2>&1
r=$?; echo "validate rc=$r"; [ $r -ne 0 ] && rc=$r
echo "--- crystal_waters.json"; cat "$S"/crystal_waters.json "$S"/*/crystal_waters.json 2>/dev/null
echo "--- restraint masks"; grep -h "restraintmask" "$S"/mini1.in "$S"/heat.in "$S"/eq*.in 2>/dev/null
echo "--- ntwprt"; grep -h "ntwprt" "$S"/md.in 2>/dev/null || echo "(no ntwprt in md.in)"
echo "rc=$rc"
exit $rc
