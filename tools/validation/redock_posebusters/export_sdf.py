#!/usr/bin/env python3
"""Exports to .sdf what PoseBusters needs from an 'molechestra redock' directory.

Runs in the 'molechestra' env (it needs rdkit + meeko + the molechestra package):
PoseBusters lives in a separate env and only reads the .sdf/.pdb this script
leaves behind.

Per system it writes, in <dir>/pb/:
  cristal.sdf    co-crystallised ligand, with the bond orders of the pose
                 (the same reconstruction molechestra.redock uses)
  pose_top1.sdf  pose 1 = the best by Vina score
  pose_best.sdf  the pose with the lowest RMSD against the crystal
                 (redock.json)
  proteina.pdb   copy of protein_raw.pdb (crystal protein, no ligand, no
                 waters, heavy atoms)

EVERYTHING without hydrogens (Chem.RemoveHs) in the three molecules: the
'molecular formula' check of PoseBusters compares the formula of the pose
against that of the crystal, and the crystal carries no H. The PoseBusters
checks we use are heavy-atom ones.

Usage: export_sdf.py <system_dir> <resname> [ref_pdb]
  ref_pdb: PDB with ONE copy of the ligand (for entries with several copies);
           if omitted, every atom with that resname is taken from full.pdb.
"""
import json
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def main() -> int:
    d = Path(sys.argv[1]).resolve()
    resname = sys.argv[2]
    ref_pdb = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    from molechestra import pdbio
    from molechestra.s07_placepose import _load_poses

    out = d / "pb"
    out.mkdir(exist_ok=True)

    poses = [Chem.RemoveHs(m) for m in _load_poses(d / "dock_out.pdbqt")]
    if not poses:
        print(f"ERROR {d.name}: no poses")
        return 2

    if ref_pdb is not None:
        block = ref_pdb.read_text(encoding="utf-8", errors="replace")
    else:
        atoms = [x for x in pdbio.iter_atoms(d / "full.pdb")
                 if x.resname == resname]
        if not atoms:
            print(f"ERROR {d.name}: no residue {resname} in full.pdb")
            return 2
        block = "\n".join([x.raw.rstrip("\n") for x in atoms] + ["END"])

    raw = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    if raw is None:
        print(f"ERROR {d.name}: RDKit did not read the crystal ligand")
        return 2
    if raw.GetNumAtoms() != poses[0].GetNumAtoms():
        print(f"ERROR {d.name}: crystal {raw.GetNumAtoms()} atoms vs pose "
              f"{poses[0].GetNumAtoms()}")
        return 2
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(poses[0], raw)
    except Exception as e:                                        # noqa: BLE001
        print(f"ERROR {d.name}: bond orders: {e}")
        return 2
    ref.SetProp("_Name", f"{d.name}_cristal_{resname}")

    rd = json.loads((d / "redock.json").read_text(encoding="utf-8"))
    i_best = int(rd["mejor_pose"])

    def write(mol, name):
        w = Chem.SDWriter(str(out / name))
        w.write(mol)
        w.close()

    poses[0].SetProp("_Name", f"{d.name}_pose1")
    poses[i_best - 1].SetProp("_Name", f"{d.name}_pose{i_best}")
    write(ref, "cristal.sdf")
    write(poses[0], "pose_top1.sdf")
    write(poses[i_best - 1], "pose_best.sdf")

    prot = d / "protein_raw.pdb"
    if not prot.exists():
        print(f"ERROR {d.name}: protein_raw.pdb is missing")
        return 2
    (out / "proteina.pdb").write_text(
        prot.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

    print(f"OK {d.name} resname={resname} heavy={ref.GetNumAtoms()} "
          f"npose={len(poses)} best={i_best} rmsd_mdprep_top1={rd['rmsd_pose1']} "
          f"rmsd_mdprep_best={rd['mejor_rmsd']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
