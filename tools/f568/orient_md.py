#!/usr/bin/env python3
"""F568 harvest: orientation of each TM helix along a trajectory.

Per frame, per helix (CA of the given residue range, 1-based topology numbers):
tilt = angle of the CA principal axis with z; depth = mean CA z minus the centre
(midpoint of the two P31 planes, minimum image). Also the depth of the first
residue of each chain range given with FIRST.

Usage: orient_md.py PRMTOP STRIDE A1-A2,B1-B2 FIRSTA,FIRSTB TRAJ [TRAJ ...]
"""
import json
import sys

import numpy as np
import pytraj as pt

top, stride = sys.argv[1], int(sys.argv[2])
helices = [tuple(int(x) for x in h.split("-")) for h in sys.argv[3].split(",")]
firsts = [int(x) for x in sys.argv[4].split(",")]
trj = pt.iterload(sys.argv[5:], top, stride=stride)
t = trj.top
hel = [t.select(f":{a}-{b}@CA") for a, b in helices]
fst = [t.select(f":{r}@CA")[0] for r in firsts]
p31 = t.select("@P31")
tilt, dep, fd = [], [], []
for fr in trj:
    x, c = fr.xyz, fr.box.values[2]
    z0 = x[hel[0], 2].mean()
    d = x[p31, 2] - z0
    d -= c * np.round(d / c)
    # the helices sit inside the bilayer: the two planes are on both sides of z0
    mid = z0 + (d[d > 0].mean() + d[d <= 0].mean()) / 2
    row_t, row_d = [], []
    for h in hel:
        q = x[h] - x[h].mean(0)
        ax = np.linalg.svd(q, full_matrices=False)[2][0]
        row_t.append(float(np.degrees(np.arccos(min(1.0, abs(ax[2]))))))
        row_d.append(float(x[h, 2].mean() - mid))
    tilt.append(row_t)
    dep.append(row_d)
    fd.append([float(x[i, 2] - mid) for i in fst])


def stat(a):
    a = np.array(a)
    return {"mean": a.mean(0).round(2).tolist(), "sd": a.std(0, ddof=1).round(2).tolist()}


print(json.dumps({"frames": len(tilt), "tilt_deg": stat(tilt), "helix_depth": stat(dep),
                  "first_ca_depth": stat(fd)}))
