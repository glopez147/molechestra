# Equivalence of the renamed package against the official prmtop of the 4ZF6 tutorial.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate molechestra
set -e
cd ~/pruebas_mdprep/alcance131_hemos
rm -rf conv && python3 convert_4zf6.py pkg_4zf6 conv
rm -rf equiv; mkdir -p equiv && cd equiv
# (A) official, without solvent, ions, 1PE or EDO
parmed -n ../pkg_4zf6/4ZF6_solv.prmtop <<'P'
strip :WAT,Na+,Cl-,1PE,EDO
outparm A.prmtop
P
# coordinates: from the MCPB pdb (the same ones the tutorial used)
grep -v " 1PE \| EDO \| WAT \|Na+\|Cl-" ../pkg_4zf6/4ZF6_mcpbpy.pdb > prot.pdb
cat > B.leap <<'L'
source leaprc.protein.ff14SB
source leaprc.water.tip3p
source leaprc.gaff2
addAtomTypes { { "M1" "Fe" "sp3" } { "Y1" "S" "sp3" } { "Y2" "N" "sp3" } { "Y3" "N" "sp3" } { "Y4" "N" "sp3" } { "Y5" "N" "sp3" } { "cG" "C" "sp2" } { "cH" "C" "sp2" } { "cI" "C" "sp3" } { "cJ" "C" "sp2" } { "cK" "C" "sp2" } { "cL" "C" "sp2" } { "cM" "C" "sp2" } { "hG" "H" "sp3" } { "hH" "H" "sp3" } { "oG" "O" "sp2" } }
CM1 = loadmol2 ../conv/CM1.mol2
HM1 = loadmol2 ../conv/HM1.mol2
FE1 = loadmol2 ../conv/FE1.mol2
loadamberparams ../conv/HEMO_4ZF6.frcmod
mol = loadpdb prot.pdb
bond mol.400.SG mol.462.FE
bond mol.461.NA mol.462.FE
bond mol.461.NB mol.462.FE
bond mol.461.NC mol.462.FE
bond mol.461.ND mol.462.FE
bond mol.399.C mol.400.N
bond mol.400.C mol.401.N
saveamberparm mol B.prmtop B.inpcrd
quit
L
tleap -f B.leap > B.log 2>&1
grep -i "warning\|error" B.log | sort | uniq -c | head
# (A) coordinates from the same pdb, same order: tleap of the original tutorial
cat > A2.leap <<'L'
source leaprc.protein.ff14SB
source leaprc.gaff
addAtomTypes { { "M1" "Fe" "sp3" } { "Y1" "S" "sp3" } { "Y2" "N" "sp3" } { "Y3" "N" "sp3" } { "Y4" "N" "sp3" } { "Y5" "N" "sp3" } }
CM1 = loadmol2 ../pkg_4zf6/CM1.mol2
HM1 = loadmol2 ../pkg_4zf6/HM1.mol2
FE1 = loadmol2 ../pkg_4zf6/FE1.mol2
loadamberparams ../pkg_4zf6/HEM.frcmod
loadamberparams ../pkg_4zf6/4ZF6_mcpbpy.frcmod
mol = loadpdb prot.pdb
bond mol.400.SG mol.462.FE
bond mol.461.NA mol.462.FE
bond mol.461.NB mol.462.FE
bond mol.461.NC mol.462.FE
bond mol.461.ND mol.462.FE
bond mol.399.C mol.400.N
bond mol.400.C mol.401.N
saveamberparm mol A2.prmtop A2.inpcrd
quit
L
tleap -f A2.leap > A2.log 2>&1
cat > sp.in <<'I'
single point gas
 &cntrl
  imin=1, maxcyc=0, ntb=0, igb=0, cut=999.0, ntpr=1,
 /
I
for x in B A2; do sander -O -i sp.in -p $x.prmtop -c $x.inpcrd -o $x.out; grep -A8 "NSTEP" $x.out | head -9; done
python3 - <<'PY'
import parmed
for n in ("A.prmtop","A2.prmtop","B.prmtop"):
    p=parmed.load_file(n)
    print(n, len(p.atoms), len(p.bonds), len(p.angles), len([d for d in p.dihedrals if not d.improper]), len([d for d in p.dihedrals if d.improper]), round(sum(a.charge for a in p.atoms),4))
PY
python3 ../h_bonds.py A.prmtop B.prmtop
