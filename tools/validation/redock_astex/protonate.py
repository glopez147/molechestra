#!/usr/bin/env python3
"""CCD SMILES -> predominant species at pH 7.4 with Open Babel (-p 7.4).

The project rule (CLAUDE.md / PROJECT.md §11) is that the docking ligand ALWAYS
comes from the SMILES, with the charge and protonation of the real species at
pH 7.4. Open Babel applies its `phmodel.txt` table (pKa rules published in the
package); no pKa is invented here. The script checks that protonation does NOT
change the heavy-atom skeleton (if it did, the RMSD against the crystal would
not be comparable).
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def obabel_ph(smiles: str, ph: float = 7.4) -> str:
    r = subprocess.run(["obabel", f"-:{smiles}", "-osmi", "-p", str(ph)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"obabel failed: {r.stderr.strip()[:300]}")
    return r.stdout.strip().split()[0]


def main() -> int:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    sel = [r for r in csv.DictReader(open(HERE / "screening.csv"))
           if r["ok"] == "True"]
    out = []
    for r in sorted(sel, key=lambda x: x["pdb"]):
        smi = r["smiles_ccd"]
        try:
            smi74 = obabel_ph(smi)
        except RuntimeError as e:
            print(f"{r['pdb']}: {e}", file=sys.stderr)
            continue
        m0, m1 = Chem.MolFromSmiles(smi), Chem.MolFromSmiles(smi74)
        if m1 is None:
            print(f"{r['pdb']}: RDKit cannot read the protonated SMILES {smi74}",
                  file=sys.stderr)
            continue
        # skeleton = the heavy-atom graph without charges or H
        def skeleton(m):
            m = Chem.Mol(m)
            for a in m.GetAtoms():
                a.SetFormalCharge(0)
                a.SetNumExplicitHs(0)
                a.SetNoImplicit(False)
            return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
        same = skeleton(m0) == skeleton(m1)
        q0, q1 = Chem.GetFormalCharge(m0), Chem.GetFormalCharge(m1)
        out.append({
            "pdb": r["pdb"], "lig": r["lig"], "resolucion": r["resolucion"],
            "heavy": r["heavy_ccd"], "rotables": r["rotables"],
            "mw": r["mw"], "smiles_ccd": smi, "carga_ccd": q0,
            "smiles_ph74": smi74, "carga_ph74": q1,
            "cambio": "si" if q0 != q1 else "no",
            "esqueleto_igual": "si" if same else "NO",
            "heavy_ph74": m1.GetNumHeavyAtoms(),
            "nombre": r["nombre"],
        })
        print(f"{r['pdb']} {r['lig']:>4}  q {q0:+d} -> {q1:+d}  "
              f"heavy {m1.GetNumHeavyAtoms()}  skeleton "
              f"{'same' if same else 'DIFFERENT'}")
    with open(HERE / "ligandos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\n{len(out)} ligands -> ligandos.csv")
    print(f"change charge at pH 7.4: "
          f"{sum(1 for r in out if r['cambio'] == 'si')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
