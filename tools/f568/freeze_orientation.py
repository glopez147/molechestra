#!/usr/bin/env python3
"""F568 option (b): freeze the protein orientation of an earlier packing.

The SA system of F568 was packed with the protein orientation MEMEMBED gave in
that run (`complex_tleapin_EMBED.pdb`), and the protein area per leaflet A_p,
hence the self-consistent count, depends on that orientation (F810). To repack
with other counts but the SAME orientation, the rigid move that takes
`complex_tleap.pdb` (the complex as molechestra wrote it, input frame) to
`complex_tleapin_EMBED.pdb` (membrane frame) is fitted on the matching atoms
and applied to the coordinates of the input mmCIF. That mmCIF then goes into
`molechestra all --membrane-orient preoriented`, so every stage (separate,
protonate, ...) runs exactly as before on a rigidly moved copy of the same
structure.

  move  COMPLEX_TLEAP.pdb EMBED.pdb INPUT.cif OUT.cif OUT.json
        fit the move (Kabsch, atoms matched in order, names checked), apply it
        to every _atom_site coordinate of INPUT.cif (only Cartn_x/y/z change)
  check EMBED.pdb SYSTEM.pdb
        CA of the protein in SYSTEM.pdb (a packed bilayer or complex PDB)
        against EMBED.pdb: RMSD after translation only (0 if the orientation
        is the same) and the angle of the best-fit rotation
"""
import json
import math
import sys

import numpy as np

NOT_PROTEIN = {"PC", "PE", "PS", "PA", "OL", "CHL", "WAT", "HOH", "DUM",
               "Na+", "Cl-", "K+", "NA", "CL"}


def read_atoms(path, ca_only=False):
    """(name, resname, xyz) of the protein ATOM/HETATM records, in file order.
    Lipids, water, ions and MEMEMBED's DUM spheres are skipped."""
    out = []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name, res = line[12:16].strip(), line[17:21].strip()
        if res in NOT_PROTEIN:
            continue
        if ca_only and name != "CA":
            continue
        out.append((name, res, (float(line[30:38]), float(line[38:46]),
                                float(line[46:54]))))
    return out


def kabsch(p, q):
    """R, t minimising |p @ R.T + t - q|; returns (R, t, rmsd)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    pc, qc = p.mean(0), q.mean(0)
    h = (p - pc).T @ (q - qc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = qc - pc @ r.T
    rmsd = float(np.sqrt(((p @ r.T + t - q) ** 2).sum(1).mean()))
    return r, t, rmsd


def rotation_angle(r):
    """Angle (degrees) of a rotation matrix."""
    c = (np.trace(r) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def translation_only_rmsd(p, q):
    """RMSD after superposing the centroids only (no rotation)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (p - p.mean(0)) - (q - q.mean(0))
    return float(np.sqrt((d ** 2).sum(1).mean()))


def matched(a, b):
    """Coordinates of two atom lists that must match one to one (same count,
    same atom name and residue name at every position)."""
    if len(a) != len(b):
        sys.exit(f"atom count differs: {len(a)} vs {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        if x[0] != y[0] or x[1] != y[1]:
            sys.exit(f"atom {i + 1} differs: {x[:2]} vs {y[:2]}")
    return np.array([x[2] for x in a]), np.array([y[2] for y in b])


def apply_to_cif(cif_in, cif_out, r, t):
    """Rigidly move every _atom_site coordinate of an mmCIF; nothing else in
    the file changes. Returns the number of atoms moved."""
    import gemmi
    doc = gemmi.cif.read(str(cif_in))
    block = doc.sole_block()
    tab = block.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z"])
    n = 0
    for row in tab:
        x = np.array([float(row[0]), float(row[1]), float(row[2])])
        y = x @ r.T + t
        for k in range(3):
            row[k] = f"{y[k]:.3f}"
        n += 1
    doc.write_file(str(cif_out))
    return n


def main(argv):
    if len(argv) >= 1 and argv[0] == "move" and len(argv) == 6:
        tleap, embed, cif_in, cif_out, js = argv[1:]
        p, q = matched(read_atoms(tleap), read_atoms(embed))
        r, t, rmsd = kabsch(p, q)
        n = apply_to_cif(cif_in, cif_out, r, t)
        info = {"from": tleap, "to": embed, "n_fit_atoms": len(p),
                "fit_rmsd_A": round(rmsd, 4), "rotation_deg": round(rotation_angle(r), 3),
                "R": r.round(8).tolist(), "t": t.round(5).tolist(),
                "cif_in": cif_in, "cif_out": cif_out, "cif_atoms_moved": n}
        open(js, "w").write(json.dumps(info, indent=1))
        print(json.dumps({k: v for k, v in info.items() if k not in ("R", "t")}))
        return 0 if rmsd < 0.01 else 1
    if len(argv) == 3 and argv[0] == "check":
        p, q = matched(read_atoms(argv[1], ca_only=True),
                       read_atoms(argv[2], ca_only=True))
        r, _, rmsd_fit = kabsch(p, q)
        out = {"n_ca": len(p), "rmsd_translation_only_A": round(translation_only_rmsd(p, q), 4),
               "rmsd_after_best_fit_A": round(rmsd_fit, 4),
               "best_fit_rotation_deg": round(rotation_angle(r), 4),
               "centroid_shift_A": [round(float(v), 3) for v in q.mean(0) - p.mean(0)]}
        print(json.dumps(out))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
