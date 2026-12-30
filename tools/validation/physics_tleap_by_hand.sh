#!/usr/bin/env bash
# PROJECT.md §14.3, "single-point energy against tleap by hand".
# Takes a system built by molechestra (SYS.prmtop/inpcrd, complex_tleap.pdb,
# solv.pdb, LIG.mol2/.frcmod), builds the SAME topology with a minimal
# tutorial-style leap.in (ff14SB + TIP3P + GAFF2, ligand from antechamber's
# .mol2, not from molechestra's .lib) and compares:
#   1) parameters atom by atom (cmp_topologies.py, ParmEd);
#   2) single-point energy with sander on CPU, term by term, with the
#      SAME coordinates (those of molechestra's SYS.inpcrd):
#      vacuum (igb=0, ntb=0, no cutoff) on the solute, and PME on the
#      whole system (the hand-built topology reads solv.pdb, the final PDB that
#      molechestra leaves, and gets the box from the inpcrd).
# Usage: physics_tleap_by_hand.sh <molechestra-dir> <output-dir>
# Needs the molechestra env active (tleap, sander, parmed). The S-S bonds are
# read from the system's own scripts/tleap_pass2.sh.
set -u
SRC=$(realpath "${1:?usage: physics_tleap_by_hand.sh <molechestra-dir> <output-dir>}")
OUT=$(realpath -m "${2:?missing output-dir}")
HERE=$(dirname "$(realpath "$0")")
export LC_ALL=C
mkdir -p "$OUT" && cd "$OUT" || exit 2
for f in complex_tleap.pdb solv.pdb LIG.mol2 LIG.frcmod SYS.prmtop SYS.inpcrd; do
  cp "$SRC/$f" . || { echo "missing $SRC/$f"; echo rc=2; exit 2; }
done
BONDS=$(grep -E '^bond mol\.' "$SRC/scripts/tleap_pass2.sh" | sed 's/mol\./m./g')

header() {
cat <<EOF
source leaprc.protein.ff14SB
source leaprc.water.tip3p
source leaprc.gaff2
LIG = loadmol2 LIG.mol2
loadamberparams LIG.frcmod
EOF
}
{ header; echo "m = loadpdb complex_tleap.pdb"; echo "$BONDS";
  echo "saveamberparm m hand_vac.prmtop hand_vac.inpcrd"; echo quit; } > leap_vac.in
{ header; echo "m = loadpdb solv.pdb"; echo "$BONDS";
  echo "saveamberparm m hand_solv.prmtop hand_solv.inpcrd"; echo quit; } > leap_solv.in
tleap -f leap_vac.in > leap_vac.out 2>&1 || { echo "tleap vac failed"; echo rc=1; exit 1; }
tleap -f leap_solv.in > leap_solv.out 2>&1 || { echo "tleap solv failed"; echo rc=1; exit 1; }
[ -s hand_vac.prmtop ] && [ -s hand_solv.prmtop ] || { echo "tleap wrote nothing"; echo rc=1; exit 1; }

# molechestra solute (no water/ions, no box) and the inpcrd box in the hand-built topology
python3 - <<'EOF' || { echo rc=1; exit 1; }
import parmed as pmd
s = pmd.load_file("SYS.prmtop", "SYS.inpcrd")
box = list(s.box)
s.strip([1 if a.residue.name in ("WAT", "Na+", "Cl-") else 0 for a in s.atoms])
s.box = None
s.save("mdprep_vac.prmtop", overwrite=True)
s.save("vac.rst7", overwrite=True)
h = pmd.load_file("hand_solv.prmtop", "hand_solv.inpcrd")
h.box = box
h.save("hand_solv_box.prmtop", overwrite=True)
print("box copied from molechestra's inpcrd:", box)
EOF

cat > vac.in <<'EOF'
single point in vacuum
 &cntrl
  imin=1, maxcyc=1, ncyc=1, ntb=0, igb=0, cut=999.0, ntpr=1,
 /
EOF
cat > pme.in <<'EOF'
single point PME (cut 9 A, molechestra's)
 &cntrl
  imin=1, maxcyc=1, ncyc=1, ntb=1, cut=9.0, ntpr=1,
 /
EOF
sander -O -i vac.in -p mdprep_vac.prmtop -c vac.rst7 -o e_mdprep_vac.out -r /dev/null -inf /dev/null
sander -O -i vac.in -p hand_vac.prmtop   -c vac.rst7 -o e_hand_vac.out   -r /dev/null -inf /dev/null
sander -O -i pme.in -p SYS.prmtop           -c SYS.inpcrd -o e_mdprep_pme.out -r /dev/null -inf /dev/null
sander -O -i pme.in -p hand_solv_box.prmtop -c SYS.inpcrd -o e_hand_pme.out   -r /dev/null -inf /dev/null

echo "=== topology: solute (stripped molechestra vs hand-written leap.in) ==="
python3 "$HERE/cmp_topologies.py" mdprep_vac.prmtop hand_vac.prmtop
echo "=== topology: solvated system (SYS.prmtop vs hand-written leap.in on solv.pdb) ==="
python3 "$HERE/cmp_topologies.py" SYS.prmtop hand_solv_box.prmtop
echo "=== sander energies (kcal/mol) ==="
python3 - <<'EOF'
import re
T = ["BOND", "ANGLE", "DIHED", "1-4 VDW", "1-4 EEL", "VDWAALS", "EEL"]
def read_energies(f):
    txt = open(f).read().split("FINAL RESULTS")[-1]
    return {k: float(v) for k, v in re.findall(r"(?<![A-Z])(BOND|ANGLE|DIHED|1-4 VDW|1-4 EEL|VDWAALS|EEL)\s*=\s*(-?\d+\.\d+)", txt)}
for mode in ("vac", "pme"):
    a, b = read_energies(f"e_mdprep_{mode}.out"), read_energies(f"e_hand_{mode}.out")
    print(f"{mode}: {'term':8s} {'mdprep':>14s} {'by hand':>14s} {'diff':>10s}")
    for k in T:
        print(f"{mode}: {k:8s} {a[k]:14.4f} {b[k]:14.4f} {b[k]-a[k]:10.4f}")
    print(f"{mode}: {'TOTAL':8s} {sum(a[k] for k in T):14.4f} {sum(b[k] for k in T):14.4f} {sum(b[k]-a[k] for k in T):10.4f}")
EOF
echo rc=0
