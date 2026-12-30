#!/usr/bin/env python3
"""Plan of the "PoseBusters-comparable" run on the Astex Diverse Set.

Buttenschoen, Morris, Deane, Chem. Sci. 2024, 15, 3130 (doi:10.1039/d3sc04185a)
docks the 85 Astex Diverse Set entries with a CUBIC box of 25 A per side
centred on the geometric centre of the heavy atoms of the crystal ligand (their
Table 3) and reports, for AutoDock Vina, 58 % of the poses with RMSD <= 2 A and
56 % with RMSD <= 2 A AND PB-valid.

This script prepares the same experiment with the molechestra protocol, maximising
n: instead of the 21 that passed the conservative criterion of
`tools/validation/redock_astex/`, every Astex entry whose ligand molechestra can
build without chemical ambiguity is included. For that:

* **several copies of the ligand**: ONE copy is chosen (the first chain/seqid
  with the full number of heavy atoms), it is written to `refs/<PDB>.pdb` and
  used as the box centre (`--center-xyz`) and as the reference of
  `molechestra redock` (`--redock-ref`). That way the comparison is unambiguous and
  there is no need to touch the code.
* **metals**: `--keep-ions` (non-bonded model; they stay in the docking
  receptor, like the "inorganic cofactors" of PoseBusters).
* **organic cofactor** (HEM, NAP, FAD, ADP, SAH, PLP, H4B...): molechestra DISCARDS
  it from the receptor in apo mode. The site is left incomplete and the
  comparison with PoseBusters, which does include it, is NOT direct: those
  entries go to a separate stratum ('C') and are not averaged with the rest.

Strata:
  A  no metal and no organic cofactor   -> comparable
  B  with metal, no organic cofactor    -> comparable (--keep-ions)
  C  with organic cofactor              -> NOT comparable (it is run and
                                           reported apart)

Outputs: plan_pb25.csv, refs/<PDB>.pdb, excluidos_pb25.csv
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
CIF = SEL / "cif"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
REFS = OUT / "refs"


def obabel_ph(smiles: str, ph: float = 7.4) -> str:
    r = subprocess.run(["obabel", f"-:{smiles}", "-osmi", "-p", str(ph)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"obabel: {r.stderr.strip()[:200]}")
    return r.stdout.strip().split()[0]


def stereo_vs_crystal(m_smiles, lines) -> str | None:
    """/b,/t,/m layers of the InChI of the SMILES against those of the crystal
    ligand (stereo taken from the coordinates). None if they match (F144)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra.redock import stereo_differs
    raw = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n",
                               removeHs=True, sanitize=False)
    # RemoveAllHs: RemoveHs leaves the [H] that defines the stereo of a C=N-H
    # (amidines of 1OWE/1YGC) and the template no longer matches the crystal
    template = Chem.RemoveAllHs(m_smiles)
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(template, raw)
    except Exception as e:                                        # noqa: BLE001
        return f"could not compare: {e}"
    return stereo_differs(template, ref)


def skeleton(m):
    """Graph of HEAVY atoms, without charges, without H and without bond orders.

    It is the invariant protonation has to preserve for the RMSD against the
    crystal to mean anything: the same heavy atoms joined the same way. That
    obabel turns an amidine into [NH2+]=C or changes a Kekule form does not
    alter that and must not count as a change of skeleton.
    """
    from rdkit import Chem
    # RemoveAllHs: an explicit '[H]' of the CCD SMILES (the ones carrying
    # double-bond stereochemistry) survives RemoveHs and would enter the graph
    # as one more node, making it look as if the skeleton had changed.
    m = Chem.RWMol(Chem.RemoveAllHs(Chem.Mol(m)))
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetIsAromatic(False)
    for b in m.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    return Chem.MolToSmiles(m.GetMol(), canonical=True)


def one_copy(cif: Path, resname: str, heavy_ccd: int):
    """(PDB lines of ONE copy of the ligand, geometric centre, label).

    The first model is walked; atoms are grouped by (chain, seqid, icode) and
    the H and the altlocs other than '' or 'A' are discarded. The first copy
    with `heavy_ccd` heavy atoms is returned; if none has them, the most
    complete one.
    """
    import gemmi
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    copies = []
    for ch in st[0]:
        for res in ch:
            if res.name != resname:
                continue
            ats = [a for a in res
                   if a.element.name != "H" and a.altloc in ("\0", "", "A")]
            if ats:
                copies.append((f"{ch.name}:{res.seqid.num}", res, ats))
    if not copies:
        raise RuntimeError(f"no residue {resname} in {cif.name}")
    copies.sort(key=lambda c: (-len(c[2]), c[0]))
    label, res, ats = next(
        (c for c in copies if len(c[2]) == heavy_ccd), copies[0])
    lines = []
    for i, a in enumerate(ats, 1):
        el = a.element.name.upper()
        name = a.name
        nm = f" {name:<3}" if len(name) < 4 else name
        lines.append(
            f"HETATM{i:5d} {nm}{'':1}{resname:>3} A{1:4d}    "
            f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}  1.00  0.00"
            f"          {el:>2}")
    n = len(ats)
    centre = (sum(a.pos.x for a in ats) / n, sum(a.pos.y for a in ats) / n,
              sum(a.pos.z for a in ats) / n)
    return lines, centre, label, n, len(copies)


ORGANIC_COFACTORS = None   # taken from the 'cofactores' column of the screening


def main() -> int:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    REFS.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(SEL / "screening.csv")))
    plan, excl = [], []
    for r in sorted(rows, key=lambda x: x["pdb"]):
        pdb, lig = r["pdb"], r["lig"]
        reason = r["motivo"]
        # chemical criteria that are NOT relaxed (see the redock_astex README)
        if "estereocentro" in reason or "stereocentre" in reason:
            excl.append({"pdb": pdb, "lig": lig,
                         "motivo": "unassigned stereocentre in the SMILES: "
                                   "ETKDG would pick an arbitrary enantiomer"})
            continue
        cif = CIF / f"{pdb}.cif"
        if not cif.exists():
            excl.append({"pdb": pdb, "lig": lig,
                         "motivo": f"{cif.name} is missing"})
            continue
        try:
            lines, centre, label, nat, ncop = one_copy(
                cif, lig, int(r["heavy_ccd"]))
        except Exception as e:                                    # noqa: BLE001
            excl.append({"pdb": pdb, "lig": lig, "motivo": f"copy: {e}"})
            continue
        if nat != int(r["heavy_ccd"]):
            excl.append({"pdb": pdb, "lig": lig,
                         "motivo": f"the most complete copy has {nat} heavy "
                                   f"atoms and the CCD declares "
                                   f"{r['heavy_ccd']}"})
            continue
        try:
            smi74 = obabel_ph(r["smiles_ccd"])
        except RuntimeError as e:
            excl.append({"pdb": pdb, "lig": lig, "motivo": str(e)})
            continue
        m0, m1 = (Chem.MolFromSmiles(r["smiles_ccd"]),
                  Chem.MolFromSmiles(smi74))
        if m1 is None or skeleton(m0) != skeleton(m1):
            excl.append({"pdb": pdb, "lig": lig,
                         "motivo": "obabel -p 7.4 changes the heavy skeleton"})
            continue
        # F144: the configuration of the SMILES has to be the crystal's (1GPK:
        # the CCD SMILES is the enantiomer). Having no unassigned stereocentre
        # is not enough.
        dif = stereo_vs_crystal(m0, lines)
        if dif:
            excl.append({"pdb": pdb, "lig": lig,
                         "motivo": "the CCD SMILES is a different stereoisomer "
                                   f"from the crystal ligand ({dif})"})
            continue
        (REFS / f"{pdb}.pdb").write_text("\n".join(lines) + "\nEND\n",
                                         encoding="utf-8")
        cof = (r["cofactores"] or "").strip()
        met = (r["metales_entrada"] or "").strip()
        stratum = "C" if cof else ("B" if met else "A")
        plan.append({
            "pdb": pdb, "lig": lig, "estrato": stratum,
            "copias": ncop, "copia_usada": label, "heavy": nat,
            "centro": "{:.3f},{:.3f},{:.3f}".format(*centre),
            "metales": met, "cofactores": cof,
            "carga_ph74": Chem.GetFormalCharge(m1),
            "smiles_ph74": smi74, "resolucion": r["resolucion"],
        })
    with open(OUT / "plan_pb25.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(plan[0]))
        w.writeheader()
        w.writerows(plan)
    with open(OUT / "excluidos_pb25.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pdb", "lig", "motivo"])
        w.writeheader()
        w.writerows(excl)
    for e in excl:
        print(f"EXCLUDED {e['pdb']} {e['lig']}: {e['motivo']}")
    for k in "ABC":
        n = sum(1 for p in plan if p["estrato"] == k)
        print(f"stratum {k}: {n}")
    print(f"{len(plan)} systems in plan_pb25.csv, {len(excl)} excluded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
