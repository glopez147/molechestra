#!/usr/bin/env bash
# RESP campaign n=50 against the published charges from Cagliari (PROJECT 14.3).
#
# Variant B: molechestra's WHOLE PROTOCOL from the SMILES, with its default
# (--resp-geometry none, RDKit/MMFF geometry). Measures how far the complete
# protocol departs from a published Merz-Kollman RESP HF/6-31G(d), at the SAME
# level and with the SAME grid. n = 50 against today's n = 1 (NADPH vs Ryde).
#
# --refresh-params is MANDATORY: without it, `param` reuses the published
# entry, which HAS their charges, and the comparison would be circular.
#
# Resumable: if <W>/LIG.mol2 already exists the compound is skipped.
set -u
REPO=~/Escritorio/mdprep
CSV=$REPO/tools/antimicrobial_library/compuestos.csv
OUT=~/resp_campana_54
LOG=$OUT/campana.log
CORES=16          # the GPU station allows up to 20 in total

mkdir -p "$OUT"
cd "$REPO" || exit 9
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra || exit 9

{
echo "start: $(date -Is) host=$(hostname) cores=$CORES"
echo "repo HEAD: $(cat "$REPO/.mdprep_head" 2>/dev/null || echo unknown)"
n=0
while IFS=, read -r compound smiles inchikey charge natoms attn key; do
  [ "$compound" = compound ] && continue    # CSV header (F855: column name)
  [ -z "$compound" ] && continue
  n=$((n+1))
  W=$OUT/$compound
  if [ -s "$W/LIG.mol2" ]; then
    echo "[$n] $compound: already there, skipped"
    continue
  fi
  rm -rf "$W"
  t0=$(date +%s)
  python3 -m molechestra ligprep -o "$W" --smiles "$smiles" --no-cofactor \
      > "$W.ligprep.out" 2>&1
  rc1=$?
  if [ $rc1 -ne 0 ]; then
    echo "[$n] $compound: ligprep rc=$rc1"
    continue
  fi
  python3 -m molechestra param -o "$W" --smiles "$smiles" --no-cofactor \
      --ff-ligand gaff2 --resp-geometry none \
      --resp-cores "$CORES" --refresh-params \
      > "$W.param.out" 2>&1
  rc2=$?
  dt=$(( $(date +%s) - t0 ))
  echo "[$n] $compound: param rc=$rc2  ${dt}s  $( [ -s "$W/LIG.mol2" ] && echo OK || echo NO_MOL2 )"
done < "$CSV"
echo "compounds processed: $n"
echo "with LIG.mol2: $(ls -d $OUT/*/LIG.mol2 2>/dev/null | wc -l)"
echo "end: $(date -Is)"
echo "rc=0"
} >> "$LOG" 2>&1
