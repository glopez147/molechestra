#!/usr/bin/env bash
# Controls of 1CA2 (PROJECT 12.16): the His3-Zn site did not hold with 12-6 and WITHOUT
# the Zn water (s_1CA2_zn_f114). Same recipe as s_1CA2_zn_f114 (chain A, CCO
# probe, screen, am1bcc, HMR, 3 x 50 ns, ntwprt auto, 10 ns chunks) and:
#   A  s_1CA2_zn_aguasitio : 12-6 (--keep-ions) + --keep-waters site
#   B  s_1CA2_zn_zaff      : ZAFF centre 6 (His3 + H2O, from 1CA2; Peters 2010)
#                            + --keep-waters site (the Zn one goes in with the site)
# wt/metales code (f7af104) in src_metales through PYTHONPATH. Built on ext4
# (~/regen_tmp_metales: on the NTFS the chmod of shutil.copy fails), copied to the NTFS
# and md-inputs is regenerated with the final path. 4 cores (taskset 0-3).
unset AMBERHOME
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
M="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
export PYTHONPATH=$M/src_metales OMP_NUM_THREADS=4 LC_ALL=C
T=~/regen_tmp_metales; mkdir -p $T
COMMON="--structure $M/1CA2.cif --chains A --center-on residues
  --center-residues A:94,A:96,A:119 --no-cofactor --smiles CCO --dock-preset screen
  --am1bcc --keep-waters site --hmr"
rc=0
for variant in aguasitio zaff; do
  s=s_1CA2_zn_$variant
  if [ $variant = aguasitio ]; then EXTRA="--keep-ions"; else EXTRA="--zn-water h2o"; fi
  echo "[$(date -Is)] === $s ($EXTRA)"
  rm -rf $T/$s
  taskset -c 0-3 python -m molechestra all -o $T/$s $COMMON $EXTRA --to validate \
    > $M/prep_$s.log 2>&1
  r=$?; echo "[$(date -Is)] $s all rc=$r"
  if [ $r -ne 0 ]; then rc=$r; continue; fi
  rm -rf $M/$s
  cp -r $T/$s $M/$s 2>/dev/null
  taskset -c 0-3 python -m molechestra md-inputs -o $M/$s --hmr --ntwprt auto \
    --chunk-ns 10 --prod-ns 50 --replicas 3 >> $M/prep_$s.log 2>&1
  r=$?; echo "[$(date -Is)] $s md-inputs rc=$r"; [ $r -ne 0 ] && rc=$r
  taskset -c 0-3 python -m molechestra validate -o $M/$s >> $M/prep_$s.log 2>&1
  r=$?; echo "[$(date -Is)] $s validate (NTFS) rc=$r"; [ $r -ne 0 ] && rc=$r
done
echo "rc=$rc"
