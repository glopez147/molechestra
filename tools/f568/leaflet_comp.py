#!/usr/bin/env python3
"""F568 harvest: lipid composition of each leaflet along a trajectory.

Per frame: bilayer centre = circular mean z of the lipid atoms
(molechestra.analysis.bilayer._centre); each head atom (P31 of PC/PE/PS heads, O1 of
CHL) is assigned to the upper (dz > 0) or lower leaflet by its minimum-image
dz. Also the number of CHL O1 within 5 A of the centre (sterols in the
mid-plane, candidates for flip-flop) per frame.

Usage: leaflet_comp.py PRMTOP STRIDE OUT_PREFIX TRAJ [TRAJ ...]
"""
import json
import sys
from collections import Counter

import numpy as np
import pytraj as pt

from molechestra import prmtop as prm
from molechestra.analysis.bilayer import _centre
from molechestra.membrane import STEROLS, lipid_residues

top, stride, prefix, trajs = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
names = [n.strip().upper() for n in prm.field(top, "ATOM_NAME")]
labels, ptrs = prm.residue_labels(top), prm.residue_pointers(top)
bounds = list(ptrs) + [len(names) + 1]
resn = []
for k, lab in enumerate(labels):
    resn += [lab.strip().upper()] * (bounds[k + 1] - bounds[k])
lipids = {x.upper() for x in lipid_residues()} | set(STEROLS)
lip_idx = np.array([i for i, r in enumerate(resn) if r in lipids])
heads, kinds = [], []
for i, (n, r) in enumerate(zip(names, resn)):
    if (r in STEROLS and n == "O1") or (
            r in lipids and r not in STEROLS and n == "P31"):
        heads.append(i)
        kinds.append(r)
heads = np.array(heads)
kinds = np.array(kinds)
types = sorted(set(kinds))
rows = []
first = last = None
side0 = None
switched = set()
for fr in pt.iterload(trajs, top, stride=stride):
    c = fr.box.values[2]
    z = fr.xyz[:, 2]
    mid = _centre(list(z[lip_idx]), c)
    d = z[heads] - mid
    d -= c * np.round(d / c)
    up = d > 0
    if side0 is None:
        side0 = up.copy()
    switched |= set(np.nonzero(up != side0)[0].tolist())
    cnt = {f"{t}_{s}": int(np.sum((kinds == t) & (up if s == "up" else ~up)))
           for t in types for s in ("up", "low")}
    chl_mid = int(np.sum((np.isin(kinds, list(STEROLS))) & (np.abs(d) < 5.0)))
    row = {"time_ps": float(fr.time), **cnt, "chl_within_5A_of_centre": chl_mid}
    rows.append(row)
    if first is None:
        first = row
    last = row
keys = list(rows[0].keys())
with open(prefix + ".dat", "w") as f:
    f.write("# " + " ".join(keys) + "\n")
    for r in rows:
        f.write(" ".join(str(r[k]) for k in keys) + "\n")
summ = {"trajectories": trajs, "stride": stride, "frames": len(rows),
        "first": first, "last": last,
        "min": {k: min(r[k] for r in rows) for k in keys[1:]},
        "max": {k: max(r[k] for r in rows) for k in keys[1:]},
        "heads_that_changed_side_vs_first_frame": len(switched),
        "changed_kinds": dict(Counter(kinds[list(switched)].tolist())) if switched else {}}
open(prefix + ".json", "w").write(json.dumps(summ, indent=1))
print(json.dumps(summ))
