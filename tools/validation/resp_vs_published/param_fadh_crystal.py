"""molechestra's RESP for FADH- (anionic reduced flavin, charge -3) on the
CRYSTALLOGRAPHIC geometry of a FAD, just as molechestra treats any cofactor
(heavy atoms from the crystal + H from RDKit, not optimised).

molechestra cannot generate FADH- on its own: the CCD has no code for the reduced
anion and the protonation of `ccd.protonation_from_bonds` comes from fixed rules
(it would give oxidised FAD, -2). Here the state is fixed with a SMILES template
of FADH- (N5-H, N3-H, N1 deprotonated, both phosphates deprotonated: 32 H,
formal charge -3, the same set of H as Stuchebrukhov's `FADH-.lib`; the
comparator checks it heavy atom by heavy atom) and the bond orders are assigned
with AssignBondOrdersFromTemplate on the connectivity of the `_chem_comp_bond`.
Then, the SAME `s06_param._run_antechamber(resp=True)` that molechestra uses.

Usage (after 'molechestra separate' with --cofactor-resname FAD):
  python param_fadh_crystal.py -- param -o DIR --structure X.cif <resp flags>
"""
import sys
import time
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from molechestra import ccd, s06_param
from molechestra.cli import make_ctx, build_parser
from molechestra.shell import setup_logging

FADH_ANION = ("Cc1cc2c(cc1C)N(CC(O)C(O)C(O)COP(=O)([O-])OP(=O)([O-])"
              "OCC3OC(C(O)C3O)n4cnc5c(N)ncnc54)C6=C(N2)C(=O)NC(=O)[N-]6")
CHARGE = -3
RES = "FDH"

args = build_parser().parse_args(sys.argv[sys.argv.index("--") + 1:])
work = Path(args.output)
setup_logging(work, "paramfadh", verbose=args.verbose, quiet=args.quiet)
ctx = make_ctx(args)

raw = work / "cof_A.pdb"
atoms = []
for at in s06_param._iter_atoms(raw):
    el = (at.element or "").strip() or at.name.strip()[:1]
    if el.upper() in ("H", "D"):
        continue
    atoms.append({"name": at.name.strip(), "element": el.capitalize(),
                   "x": at.x, "y": at.y, "z": at.z})
names = {a["name"] for a in atoms}
bonds = [b for b in ccd.component_bonds(Path(args.structure), "FAD")
         if b["a1"] in names and b["a2"] in names]
print(f"crystal: {len(atoms)} heavy atoms, {len(bonds)} bonds from the CCD")

rw = Chem.RWMol()
idx = {}
for a in atoms:
    idx[a["name"]] = rw.AddAtom(Chem.Atom(a["element"]))
for b in bonds:
    rw.AddBond(idx[b["a1"]], idx[b["a2"]], Chem.BondType.SINGLE)
mol = rw.GetMol()
conf = Chem.Conformer(mol.GetNumAtoms())
for a in atoms:
    conf.SetAtomPosition(idx[a["name"]], Point3D(a["x"], a["y"], a["z"]))
mol.AddConformer(conf, assignId=True)
template = Chem.MolFromSmiles(FADH_ANION)
assert Chem.GetFormalCharge(template) == CHARGE
mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
Chem.SanitizeMol(mol)
Chem.Kekulize(mol, clearAromaticFlags=True)
with_h = Chem.AddHs(mol, addCoords=True)
n_h = sum(1 for x in with_h.GetAtoms() if x.GetAtomicNum() == 1)
q = Chem.GetFormalCharge(with_h)
print(f"FADH-: {with_h.GetNumAtoms()} atoms, {n_h} H, formal charge {q:+d}")
assert (with_h.GetNumAtoms(), n_h, q) == (85, 32, CHARGE)

order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
         Chem.BondType.TRIPLE: 3}
name_of = {v: k for k, v in idx.items()}
c = with_h.GetConformer()
hydrogens, h_bonds, heavy = [], [], []
k = 0
for x in with_h.GetAtoms():
    if x.GetAtomicNum() != 1:
        continue
    k += 1
    p = c.GetAtomPosition(x.GetIdx())
    name = f"H{k}"
    name_of[x.GetIdx()] = name
    hydrogens.append({"name": name, "element": "H", "x": p.x, "y": p.y,
                       "z": p.z})
for b in with_h.GetBonds():
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    d = {"a1": name_of[i], "a2": name_of[j], "order": order[b.GetBondType()]}
    hs = (with_h.GetAtomWithIdx(i).GetAtomicNum() == 1
          or with_h.GetAtomWithIdx(j).GetAtomicNum() == 1)
    (h_bonds if hs else heavy).append(d)
ref = work / f"{RES}_param_ref.mol2"
ref.write_text(ccd.mol2_from_component(atoms, heavy, resname=RES,
                                       hydrogens=hydrogens, h_bonds=h_bonds),
               encoding="utf-8")

gaff, cm = s06_param.resolve_ligand_ff(args)
t0 = time.time()
level, _meta = s06_param._run_antechamber(
    ctx, ref=ref, out_mol2=work / f"{RES}.mol2", out_frcmod=work / f"{RES}.frcmod",
    out_lib=work / f"{RES}.lib", resname=RES, charge=CHARGE, gaff=gaff,
    charge_model=cm, tag=f"cofactor {RES} (FADH- from crystalline FAD)",
    fmt="mol2", resp=True)
print(f"level reached: {level}; {time.time() - t0:.0f} s")
sys.exit(0 if level == "resp" else 3)
