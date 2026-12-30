#!/usr/bin/env bash
# Builds the water box of one molecule for the hydration free energy.
#   build.sh MOL2 FRCMOD GAFF(gaff|gaff2) OUTPUT
# tleap (env molechestra): GAFF/GAFF2 + TIP3P, cubic box with 14 A of water around the solute
# (FreeSolv uses rcoulomb 1.2 nm: the box has to be > 2.4 nm). parmed (env fesolv):
# prmtop -> topol.top/conf.gro with the solute as moleculetype MOL (couple-moltype).
set -eu
MOL2=$(readlink -f "$1"); FRC=$(readlink -f "$2"); GAFF=$3; OUT=$4
source ~/anaconda3/etc/profile.d/conda.sh
mkdir -p "$OUT"; cd "$OUT"
conda activate molechestra
cat > tleap.in <<EOF
source leaprc.$GAFF
source leaprc.water.tip3p
loadamberparams $FRC
m = loadmol2 $MOL2
check m
saveamberparm m gas.prmtop gas.inpcrd
solvatebox m TIP3PBOX 14.0 iso
saveamberparm m solv.prmtop solv.inpcrd
quit
EOF
tleap -f tleap.in > tleap.log 2>&1
grep -q "Errors = 0" <(grep "Errors =" tleap.log | tail -1) || { echo "tleap reported errors"; tail -20 tleap.log; exit 1; }
[ -s solv.prmtop ] || { echo "no solv.prmtop"; exit 1; }
conda activate fesolv
python - <<'EOF'
import parmed as pmd
s = pmd.load_file("solv.prmtop", "solv.inpcrd")
s.residues[0].name = "MOL"
q = sum(a.charge for a in s.residues[0].atoms)
s.save("topol.top", format="gromacs", overwrite=True)
s.save("conf.gro", overwrite=True)
txt = open("topol.top").read()
# the solute has to be its own moleculetype called MOL and the water has to be rigid
blocks = txt.split("[ moleculetype ]")
names = [b.strip().splitlines()[1].split()[0] for b in blocks[1:]
           if len(b.strip().splitlines()) > 1]
print("moleculetypes:", names, "| solute charge %.4f" % q,
      "| n_res", len(s.residues), "| box (A)", [round(x, 2) for x in s.box[:3]])
assert names[0] == "MOL", names
assert "settles" in txt, "the water did not get [ settles ]: it would not be rigid TIP3P"
assert abs(q) < 1e-3, q
EOF
echo "build OK $(date -Is)"
