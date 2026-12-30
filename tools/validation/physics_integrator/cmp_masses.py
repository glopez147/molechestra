"""Compares two prmtops (without and with --hmr): only the masses of the H and their heavy atoms should differ."""
import sys

import numpy as np
import parmed as pmd

a = pmd.load_file(sys.argv[1])
b = pmd.load_file(sys.argv[2])
ma = np.array([x.mass for x in a.atoms])
mb = np.array([x.mass for x in b.atoms])
print("natoms", len(ma), len(mb), "total mass", ma.sum(), mb.sum())
d = np.abs(ma - mb) > 1e-6
print("atoms with a different mass", d.sum())
h = [x for x in b.atoms if x.element == 1]
print("H with mass", sorted({round(x.mass, 3) for x in h})[:5],
      "residues with repartitioned H", sorted({b.atoms[i].residue.name for i in np.where(d)[0]}))
for attr in ("charge", "type"):
    print(attr, "equal:", all(getattr(x, attr) == getattr(y, attr)
                                for x, y in zip(a.atoms, b.atoms, strict=True)))
print("bonds", len(a.bonds), len(b.bonds), "box", a.box, b.box)
