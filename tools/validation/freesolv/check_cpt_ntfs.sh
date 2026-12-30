#!/usr/bin/env bash
# F163: check on the lab server NTFS (ntfs-3g) of the checkpoint fix in fe_molecule.sh.
# In a temporary folder inside $MOLECHESTRA_VALIDATION_BASE it takes the prod.tpr of the methanol control, plants an
# old prod.cpt (copy of the real prod.cpt of that window) and runs -nsteps 3000 on CPU with 1 thread:
#   old: the mdrun() from before F163 (no -cpt, no .cpt removal)  -> expected rc=1 and no prod.gro
#   new: the rm -f of run_step() + the current mdrun() of fe_molecule.sh -> expected rc=0 with prod.gro
# Exits with 0 only if both behave as expected. Removes the temporary folder at the end.
#   check_cpt_ntfs.sh [FE_MOLECULE.sh]
set -u
S=$(dirname "$(readlink -f "$0")")
FE=$(readlink -f "${1:-$S/fe_molecule.sh}")
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}"
CTRL=$BASE/validacion_20261111/freesolv/validacion_cpu500/mobley_1636752/lambda_00
[ -s "$CTRL/prod.tpr" ] && [ -s "$CTRL/prod.cpt" ] || { echo "missing $CTRL/prod.tpr or prod.cpt"; exit 2; }
# same env as fe_molecule.sh
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate gmxval; set -u
NT=1; export GMXDEV=cpu
L_MDRUN=$(grep -E '^mdrun\(\) \{' "$FE"); L_RM=$(grep -E '^ +rm -f \$1\.cpt' "$FE")
[ -n "$L_MDRUN" ] && [ -n "$L_RM" ] || { echo "cannot find mdrun() or the rm -f of run_step() in $FE"; exit 2; }
echo "fe_molecule.sh: $FE (md5 $(md5sum < "$FE" | cut -c1-32))"
echo "new mdrun: $L_MDRUN"; echo "new rm:    $L_RM"
old() { gmx mdrun -deffnm $1 -ntmpi 1 -ntomp $NT -pin off -nb ${GMXNB:-${GMXDEV:-auto}} -pme ${GMXDEV:-auto} > $1.mdrun.log 2>&1; }
eval "$L_MDRUN"   # defines mdrun() exactly as it is in fe_molecule.sh
new() { eval "${L_RM#"${L_RM%%[![:space:]]*}"}"; mdrun "$@"; }
# -nsteps 3000 without touching the tpr: it is appended to the gmx mdrun line
gmx() { if [ "$1" = mdrun ]; then shift; command gmx mdrun -nsteps 3000 "$@"; else command gmx "$@"; fi; }
T=$(mktemp -d "$BASE/chequeo_cpt_f163.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
echo "temporary: $T ($(df -T "$T" | awk 'NR==2{print $2}'))"
ok=0
for v in old new; do
  mkdir "$T/$v"; cd "$T/$v" || exit 2
  cp "$CTRL/prod.tpr" "$CTRL/prod.cpt" .
  t0=$(date +%s); $v prod; rc=$?
  gro=no; [ -s prod.gro ] && gro=yes
  echo "$v: rc=$rc prod.gro=$gro $(( $(date +%s) - t0 )) s; cpt: $(ls -l prod*.cpt 2>/dev/null | awk '{printf "%s(%s) ", $9, $5}')"
  grep -m1 -E 'Cannot rename|Fatal error' -A1 prod.mdrun.log 2>/dev/null | sed 's/^/   /'
  if [ $v = old ]; then [ $rc -ne 0 ] && [ $gro = no ] && ok=$((ok + 1))
  else [ $rc -eq 0 ] && [ $gro = yes ] && ok=$((ok + 1)); fi
done
cd ~
if [ $ok -eq 2 ]; then echo "F163 CHECK: OK (old fails, new writes prod.gro)"; exit 0; fi
echo "F163 CHECK: FAILED ($ok/2 as expected)"; exit 1
