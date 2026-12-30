#!/usr/bin/env bash
# 2AHJ_A, 1OAC_A and s_4AZU_cu were built BEFORE the F67 fix (with --chains
# A, --keep-ions brought in the ions of ALL chains): their ions_xtal.pdb carries
# loose ions from the discarded chains. Re-entering at tleap drags them along,
# so re-entry is at 'separate' (same arguments, from state.json; only
# --structure with an absolute path, the stored one is relative to another folder).
# Runs in ~/regen_tmp (ext4): on the NTFS, paramcache's shutil.copy fails
# in chmod (Errno 1). Afterwards it is copied back to the NTFS and the tmp is deleted.
unset AMBERHOME PYTHONPATH
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
export OMP_NUM_THREADS=4 LC_ALL=C
R="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/regen6"
T=~/regen_tmp
mkdir -p $T
cd ~/mdprep
for par in 2AHJ_A:2AHJ s_4AZU_cu:4AZU 1OAC_A:1OAC; do
  s=${par%%:*}; c=${par##*:}
  rm -rf $T/$s; cp -r $R/$s $T/$s
  python -m molechestra all --from separate --to validate -o $T/$s --structure $R/$c.cif \
    > $R/regen_sep_$s.log 2>&1
  rc=$?
  echo "[$(date -Is)] $s rc=$rc"
  if [ $rc -eq 0 ]; then
    rm -rf $R/${s}.pre_separate && mv $R/$s $R/${s}.pre_separate
    cp -r $T/$s $R/$s 2>/dev/null; rm -rf $T/$s
  fi
done
rmdir $T 2>/dev/null
echo "rc=0"
