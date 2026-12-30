#!/usr/bin/env python3
"""F568 harvest: is the leaflet difference of A_p a property of the protein or of
the slab thickness? Per frame (stride), the P31 plane depth of each leaflet
(mean |dz| of its P31 to the centre) and A_p recomputed with BOTH slabs of the
same thickness h = the thinner leaflet's depth that frame (same Bondi discs and
grid as protein_area.py).

Usage: ap_alt.py TOOLS_DIR PRMTOP STRIDE OUT.json TRAJ [TRAJ ...]
"""
import json
import sys

import numpy as np
import pytraj as pt

sys.path.insert(0, sys.argv[1])
from protein_area import BONDI, union_area, summary  # noqa: E402

from molechestra import prmtop as prm  # noqa: E402
from molechestra.analysis.bilayer import _centre  # noqa: E402
from molechestra.membrane import STEROLS, lipid_residues  # noqa: E402
from molechestra.resnames import BULK_SOLVENT  # noqa: E402

top, stride, out, trajs = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
names = [n.strip().upper() for n in prm.field(top, "ATOM_NAME")]
znum = [int(x) for x in prm.field(top, "ATOMIC_NUMBER")]
labels, ptrs = prm.residue_labels(top), prm.residue_pointers(top)
bounds = list(ptrs) + [len(names) + 1]
resn = []
for k, lab in enumerate(labels):
    resn += [lab.strip().upper()] * (bounds[k + 1] - bounds[k])
lipids = {x.upper() for x in lipid_residues()} | set(STEROLS)
solvent = {s.upper() for s in BULK_SOLVENT}
heads = np.array([i for i, (n, r) in enumerate(zip(names, resn))
                  if r in lipids and n == "P31"])
lip_idx = np.array([i for i, r in enumerate(resn) if r in lipids])
prot = np.array([i for i, r in enumerate(resn) if r not in lipids and r not in solvent])
radii = np.array([BONDI[znum[i]] for i in prot])
d_up, d_low, a_up, a_low = [], [], [], []
for fr in pt.iterload(trajs, top, stride=stride):
    a, b, c = fr.box.values[:3]
    z = fr.xyz[:, 2]
    mid = _centre(list(z[lip_idx]), c)

    def dz(v):
        d = v - mid
        return d - c * np.round(d / c)

    hz = dz(z[heads])
    top_d, bot_d = hz[hz > 0].mean(), -hz[hz <= 0].mean()
    h = min(top_d, bot_d)
    p = fr.xyz[prot].copy()
    ref = p[0, :2]
    for k, L in ((0, a), (1, b)):
        p[:, k] -= L * np.round((p[:, k] - ref[k]) / L)
    pz = dz(p[:, 2])
    up = (pz > 0) & (pz <= h)
    lo = (pz <= 0) & (pz >= -h)
    d_up.append(float(top_d))
    d_low.append(float(bot_d))
    a_up.append(union_area(p[up, :2], radii[up]))
    a_low.append(union_area(p[lo, :2], radii[lo]))
res = {"trajectories": trajs, "stride": stride, "frames": len(a_up),
       "p31_depth_upper": summary(d_up), "p31_depth_lower": summary(d_low),
       "ap_equal_slab_upper": summary(a_up), "ap_equal_slab_lower": summary(a_low)}
open(out, "w").write(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "trajectories"}))
