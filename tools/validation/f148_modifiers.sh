#!/bin/bash
# F148: GROMACS 2026.3 single-point energy (gmx mdrun -rerun, CPU, 4 threads)
# with vdw/coulomb-modifier = None (what the export writes since F148) and with
# Potential-shift (the GROMACS default, what was left before), against sander
# (s_pme5_gro.out from the physics_export.sh recipe, run t2b, same
# conf.gro coordinates, same PME alpha/grid/order). System: 1CRN + ethanol.
set -u
F="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica"
T2B=$F/t2b
D=$F/f148
mkdir -p "$D" && cd "$D" || exit 2
cp -f "$T2B"/conf.gro "$T2B"/topol.top "$T2B"/sp.mdp "$T2B"/s_pme5_gro.out . || { echo "rc=2"; exit 2; }
grep -iE "modifier" sp.mdp
sed -e 's/^coulomb-modifier.*/coulomb-modifier = Potential-shift/' \
    -e 's/^vdw-modifier.*/vdw-modifier    = Potential-shift/' sp.mdp > sp_shift.mdp
grep -iE "modifier" sp_shift.mdp
source ~/anaconda3/etc/profile.d/conda.sh
set +u
conda activate gmxval || { echo "rc=3"; exit 3; }
gmx --version 2>/dev/null | grep -E "GROMACS version|Precision"
for V in none shift; do
  M=sp.mdp; [ "$V" = shift ] && M=sp_shift.mdp
  gmx grompp -f $M -c conf.gro -p topol.top -o sp_$V.tpr -po mdout_$V.mdp > grompp_$V.log 2>&1 \
     || { tail -20 grompp_$V.log; echo "rc=4"; exit 4; }
  taskset -c 0-3 gmx mdrun -s sp_$V.tpr -rerun conf.gro -deffnm sp_$V -nt 4 -ntmpi 1 -nb cpu -pme cpu \
     > mdrun_$V.log 2>&1 || { tail -20 mdrun_$V.log; echo "rc=5"; exit 5; }
  echo "gmx $V ok"
done
conda activate molechestra
python3 - <<'PY'
import json, re
T = ["BOND", "ANGLE", "DIHED", "1-4 VDW", "1-4 EEL", "VDWAALS", "EEL"]
def sander(f):
    txt = open(f).read().split("FINAL RESULTS")[-1]
    d = {k: float(v) for k, v in re.findall(r"(?<![A-Z])(BOND|ANGLE|DIHED|1-4 VDW|1-4 EEL|VDWAALS|EEL)\s*=\s*(-?\d+\.\d+)", txt)}
    d["TOTAL"] = sum(d[k] for k in T); return d
def gmx(f):
    lines = open(f).read().splitlines()
    i = max(k for k, l in enumerate(lines) if "Energies (kJ/mol)" in l)
    vals = {}; k = i + 1
    while k + 1 < len(lines) and lines[k].strip():
        nam, num = lines[k], lines[k + 1]
        for c in range(0, len(nam), 15):
            n = nam[c:c + 15].strip()
            if n: vals[n] = float(num[c:c + 15]) / 4.184
        k += 2
    d = {"BOND": vals.get("Bond", 0), "ANGLE": vals.get("Angle", 0),
         "DIHED": vals.get("Proper Dih.", 0) + vals.get("Improper Dih.", 0) + vals.get("Per. Imp. Dih.", 0),
         "1-4 VDW": vals.get("LJ-14", 0), "1-4 EEL": vals.get("Coulomb-14", 0),
         "VDWAALS": vals.get("LJ (SR)", 0) + vals.get("Disper. corr.", 0),
         "EEL": vals.get("Coulomb (SR)", 0) + vals.get("Coul. recip.", 0)}
    d["TOTAL"] = sum(d[k] for k in T); d["_crudo"] = vals; return d
f = {"sander": sander("s_pme5_gro.out"), "gmx_none": gmx("sp_none.log"), "gmx_shift": gmx("sp_shift.log")}
for k in ("gmx_none", "gmx_shift"):
    print(k, "raw (kcal/mol):", {a: round(b, 4) for a, b in f[k]["_crudo"].items()})
print("\nDifferences = gmx - sander, kcal/mol (relative); same coordinates (conf.gro)")
print(f"{'term':8s} {'sander':>14s} {'gmx None':>24s} {'gmx Potential-shift':>24s}")
for t in T + ["TOTAL"]:
    r = f["sander"][t]
    c = [f"{f[o][t] - r:+11.4f} ({(f[o][t] - r) / abs(r):+.1e})" for o in ("gmx_none", "gmx_shift")]
    print(f"{t:8s} {r:14.4f} {c[0]:>24s} {c[1]:>24s}")
json.dump(f, open("energias_f148.json", "w"), indent=1)
PY
echo "=== end $(date -Is) rc=$?"
