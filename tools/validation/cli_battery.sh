#!/usr/bin/env bash
# Battery of PROJECT.md §14.3, first block (the cheap tests):
#   A. fault injection: each one has to give rc != 0 and a message that
#      names the cause (F103 turned up this way);
#   B. re-entry and idempotence: each stage twice, and after changing
#      an input;
#   C. every CLI option end to end (--water, --box-shape, --hmr,
#      --thermostat/--barostat, --sf, --ion-model, export) up to pmemd
#      (minimisation + 1000 steps of heat, smoke.sh) or OpenMM.
# Systems: crambin 1CRN + ethanol (small, no metals) and a copy of the
# 1CA2 campaign (non-bonded Zn) for --ion-model.
#
# Usage (on the GPU station, detached):
#   setsid nohup bash cli_battery.sh <output-dir> > bateria.out 2>&1 < /dev/null &
# Result: <output-dir>/resultados.tsv (case, OK/FAIL/INFO, detail) and a
# final 'rc=' line in the output.
set -u
OUT=$(realpath -m "${1:?usage: cli_battery.sh <output-dir>}")
HERE=$(dirname "$(realpath "$0")")
CRN=${CRN_CIF:-$HOME/pruebas_mdprep/f5_test/1CRN.cif}
CA2=${CA2_DIR:-$HOME/pruebas_mdprep/campania/s_1CA2_zn}
NJ=${NJOBS:-8}                    # smoke runs in parallel (the GPU station: <= 20 cores)

source ~/miniconda3/etc/profile.d/conda.sh && conda activate molechestra || exit 2
mkdir -p "$OUT" && cd "$OUT" || exit 2
RES=$OUT/resultados.tsv
: > "$RES"
mdp() { python3 -m molechestra "$@"; }
rec() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" | tee -a "$RES"; }
last_error() { grep -iE "error|abort|missing|not exist|not found|invalid|empty" "$1" | tail -1 | cut -c1-160; }

args_with() {  # the base crambin build, with the structure passed in
  ARGS=(--structure "$1" --no-cofactor --smiles CCO --center-on xyz
        --center-xyz 9,10,7 --box 20,20,20 --dock-preset screen --am1bcc)
}
args_with "$CRN"; BASE_ARGS=("${ARGS[@]}")

# --------------------------------------------------------------- base ------
mdp all -o base "${BASE_ARGS[@]}" > base.log 2>&1 \
  && mdp md-inputs -o base --replicas 1 >> base.log 2>&1
rc=$?
[ $rc -eq 0 ] && [ -s base/SYS.prmtop ] || { rec base FAIL "rc=$rc $(last_error base.log)"; echo "rc=1"; exit 1; }
rec base OK "1CRN+ethanol built (rc=0)"

# ------------------------------------------------- A. fault injection -----
# expect_fail <case> <regex that has to appear in the log> <command...>
expect_fail() {
  local n=$1 re=$2; shift 2
  "$@" > "A_$n.log" 2>&1; local rc=$?
  if [ $rc -ne 0 ] && grep -qiE -- "$re" "A_$n.log"; then
    rec "A_$n" OK "rc=$rc: $(grep -iE -- "$re" "A_$n.log" | head -1 | cut -c1-140)"
  else
    rec "A_$n" FAIL "rc=$rc (expected rc!=0 and /$re/): $(last_error "A_$n.log")"
  fi
}
copy() { rm -rf "$2"; cp -a "$1" "$2"; }

expect_fail invalid_smiles "smiles" \
  mdp all -o A_smi --structure "$CRN" --no-cofactor --smiles 'C1CC(' --to ligprep
expect_fail wrong_charge "charge" \
  mdp all -o A_carga --structure "$CRN" --no-cofactor --smiles CCO --charge 1 --to ligprep
expect_fail missing_structure "noexiste" \
  mdp all -o A_noest --structure "$OUT/noexiste.cif" --no-cofactor --smiles CCO --to separate
# internal gap: residues 20-22 of crambin are deleted
awk '!(/^(ATOM|HETATM)/ && substr($0,23,4)+0>=20 && substr($0,23,4)+0<=22)' \
  base/full.pdb > A_hueco.pdb
args_with "$OUT/A_hueco.pdb"
expect_fail gap_abort "gap" mdp all -o A_hueco "${ARGS[@]}" --on-gaps abort
# protein "with H" that has no H
grep -E "^(ATOM|TER|END)" base/protein_raw.pdb > A_sinH.pdb
expect_fail protein_h_without_H "hydrogen" \
  mdp all -o A_sinH "${BASE_ARGS[@]}" --protein-h "$OUT/A_sinH.pdb"
for f in LIG.frcmod LIG.lib; do          # tleap does not read LIG.mol2 (it uses the .lib)
  copy base "A_vacio_$f"; : > "A_vacio_$f/$f"
  expect_fail "empty_$f" "${f//./\\.}" mdp tleap -o "A_vacio_$f" --force
done
copy base A_inpcrd; : > A_inpcrd/SYS.inpcrd
expect_fail empty_inpcrd "inpcrd" mdp validate -o A_inpcrd --force
copy base A_prmtop; head -c 20000 base/SYS.prmtop > A_prmtop/SYS.prmtop
expect_fail truncated_prmtop "prmtop" mdp validate -o A_prmtop --force

# ----------------------------------------- B. re-entry and idempotence ----
md5() {  # the prmtop without its first line: %VERSION carries date and time
  case $1 in *.prmtop) sed 1d "$1" 2>/dev/null | md5sum | cut -c1-32;;
             *) md5sum "$1" 2>/dev/null | cut -c1-32;; esac
}
copy base B
p0=$(md5 B/SYS.prmtop); c0=$(md5 B/SYS.inpcrd)
for st in separate protonate ligprep recprep dock param placepose assemble tleap validate md-inputs; do
  mdp "$st" -o B > "B_$st.log" 2>&1; rc=$?
  [ $rc -eq 0 ] && rec "B_reentry_$st" OK "rc=0" \
                || rec "B_reentry_$st" FAIL "rc=$rc: $(last_error "B_$st.log")"
done
mdp all -o B "${BASE_ARGS[@]}" > B_all.log 2>&1; rc=$?
if [ $rc -ne 0 ] || [ "$(md5 B/SYS.prmtop)" != "$p0" ]; then
  rec B_all_twice FAIL "rc=$rc prmtop $(md5 B/SYS.prmtop) vs $p0"
elif [ "$(md5 B/SYS.inpcrd)" = "$c0" ]; then
  rec B_all_twice OK "rc=0, identical prmtop and inpcrd"
else   # the addionsrand salt depends on the clock (F111)
  rec B_all_twice INFO "identical prmtop; different inpcrd (salt positions, F111)"
fi
# same stage forced: is tleap deterministic?
mdp tleap -o B --force > B_force1.log 2>&1; p1=$(md5 B/SYS.prmtop); c1=$(md5 B/SYS.inpcrd)
mdp tleap -o B --force > B_force2.log 2>&1; p2=$(md5 B/SYS.prmtop); c2=$(md5 B/SYS.inpcrd)
[ "$p1" = "$p2" ] && [ "$c1" = "$c2" ] && rec B_tleap_force_deterministic OK "identical prmtop/inpcrd" \
  || rec B_tleap_force_deterministic INFO "prmtop same=$([ "$p1" = "$p2" ] && echo yes || echo no) inpcrd same=$([ "$c1" = "$c2" ] && echo yes || echo no)"
# change an input WITHOUT --force: it either re-runs or aborts saying so; it
# never silently keeps the old prmtop
before=$(md5 B/SYS.prmtop)
mdp tleap -o B --salt-mM 50 > B_cambio_sal.log 2>&1; rc=$?
if [ $rc -ne 0 ]; then
  grep -qiE "salt" B_cambio_sal.log && rec B_salt_change_without_force OK "aborts naming the change (rc=$rc)" \
    || rec B_salt_change_without_force FAIL "aborts without saying why: $(last_error B_cambio_sal.log)"
elif [ "$(md5 B/SYS.prmtop)" != "$before" ]; then
  rec B_salt_change_without_force OK "re-ran with the new salt"
else
  rec B_salt_change_without_force FAIL "rc=0 and the prmtop did not change: --salt-mM 50 silently ignored"
fi
# change the input FILE (same path, another coordinate) without --force
copy base B2; cp "$CRN" B2_in.cif; args_with "$OUT/B2_in.cif"
mdp all -o B2 "${ARGS[@]}" > B2_a.log 2>&1
python3 - "$OUT/B2_in.cif" <<'PY'
import sys, gemmi
st = gemmi.read_structure(sys.argv[1]); a = st[0][0][10][0]
a.pos = gemmi.Position(a.pos.x + 0.5, a.pos.y, a.pos.z)
st.make_mmcif_document().write_file(sys.argv[1])
PY
before=$(md5 B2/full.pdb)
mdp all -o B2 "${ARGS[@]}" > B2_b.log 2>&1; rc=$?
if [ $rc -ne 0 ]; then
  rec B_file_change_without_force INFO "aborts (rc=$rc): $(last_error B2_b.log)"
elif [ "$(md5 B2/full.pdb)" != "$before" ]; then
  rec B_file_change_without_force OK "detected the changed file and re-ran"
else
  rec B_file_change_without_force FAIL "rc=0 and full.pdb did not change: silently used the old structure"
fi

# --------------------------------------- C. options end to end ------------
SMOKES=()
prepare() {  # <case> <source> <tleap args...>  -> tleap+validate+md-inputs
  local n=$1 src=$2; shift 2
  copy "$src" "$n"
  { mdp tleap -o "$n" --force "$@" && mdp validate -o "$n" --force \
      && mdp md-inputs -o "$n" --force --replicas 1 "${MDARGS[@]}"; } > "$n.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then SMOKES+=("$n"); else rec "$n" FAIL "prep rc=$rc: $(last_error "$n.log")"; fi
}
MDARGS=()
for w in tip3p spce tip4pew opc opc3; do prepare "C_water_$w" base --water "$w"; done
prepare C_box base --box-shape box
prepare C_hmr base --hmr
MDARGS=(--thermostat berendsen --barostat berendsen)
prepare C_berendsen base
MDARGS=()
for m in 126 1264 hfe iod; do
  for w in tip3p opc; do prepare "C_ion_${m}_$w" "$CA2" --ion-model "$m" --water "$w"; done
done
# --sf vinardo: docking again, and from there up to validate
copy base C_vinardo
mdp all -o C_vinardo "${BASE_ARGS[@]}" --sf vinardo --from dock --to validate --force > C_vinardo.log 2>&1; rc=$?
[ $rc -eq 0 ] && rec C_vinardo OK "dock+...+validate rc=0" || rec C_vinardo FAIL "rc=$rc: $(last_error C_vinardo.log)"

# smoke run of each prepared system (serial pmemd, in parallel)
printf '%s\n' "${SMOKES[@]}" | xargs -P "$NJ" -I{} bash "$HERE/smoke.sh" "$OUT/{}" "$OUT/humo_{}"
for n in "${SMOKES[@]}"; do
  r=$(cat "humo_$n/resultado.txt" 2>/dev/null || echo "NO_RESULT")
  case $r in OK*) rec "$n" OK "$r";; *) rec "$n" FAIL "$r";; esac
done
# checks of what each input says
grep -q "ntt *= *1" C_berendsen/heat.in && grep -q "barostat *= *1" C_berendsen/eq*.in \
  && rec C_berendsen_inputs OK "ntt=1 and barostat=1" || rec C_berendsen_inputs FAIL "md.in without ntt=1/barostat=1"
grep -q "dt *= *0.004" C_hmr/md.in && rec C_hmr_dt OK "dt=0.004" || rec C_hmr_dt FAIL "md.in without dt=0.004"

# OpenMM export: the generated script, run on CPU for a few steps
mdp export -o base --format openmm > C_openmm.log 2>&1; rc=$?
if [ $rc -eq 0 ]; then
  (cd base/openmm && sed -e 's/^HEAT_STEPS = .*/HEAT_STEPS = 1000/' -e 's/^EQ_STEPS = .*/EQ_STEPS = 200/' \
      -e 's/^PROD_STEPS = .*/PROD_STEPS = 500/' run_md.py > run_corto.py \
   && OPENMM_CPU_THREADS=4 python3 run_corto.py --platform CPU) >> C_openmm.log 2>&1; rc=$?
  [ $rc -eq 0 ] && rec C_export_openmm OK "short run_md.py on CPU rc=0" \
                || rec C_export_openmm FAIL "rc=$rc: $(tail -2 C_openmm.log | tr '\n' ' ' | cut -c1-160)"
else
  rec C_export_openmm FAIL "export rc=$rc: $(last_error C_openmm.log)"
fi
# GROMACS export: without gmx on the GPU station only what it writes is checked
mdp export -o base --format gromacs > C_gromacs.log 2>&1; rc=$?
[ $rc -eq 0 ] && [ -s base/gromacs/topol.top ] && [ -s base/gromacs/conf.gro ] \
  && rec C_export_gromacs OK "topol.top + conf.gro (no grompp: there is no gmx)" \
  || rec C_export_gromacs FAIL "rc=$rc: $(last_error C_gromacs.log)"
# and with C4 it has to abort (F105)
expect_fail gromacs_with_c4 "12-6-4|C4" mdp export -o C_ion_1264_tip3p --format gromacs

echo "summary: $(grep -c $'\tOK\t' "$RES") OK, $(grep -c $'\tFAIL\t' "$RES") FAIL, $(grep -c $'\tINFO\t' "$RES") INFO"
echo "rc=0"
