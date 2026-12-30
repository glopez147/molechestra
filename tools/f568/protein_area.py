#!/usr/bin/env python3
"""F568: cross-section of the protein inside each leaflet, measured on a trajectory.

Definition (molechestra's own, declared; no published standard was found, ANALISIS F568):
per frame, the bilayer centre is the circular mean z of the lipid atoms
(`analysis.bilayer._centre`) and each leaflet slab runs from the centre to the mean z
of its phosphate head atoms (P31), so both leaflets are defined by the same atom.
The sterol O1 is not used for the plane: it does not sit at the phosphate depth
(packed 1AFO bilayer, measured 2026-12-08: P31 of the cholesterol leaflet at mean
z -18.7 A, n = 105; CHL O1 at -19.8 A, n = 26), and mixing it in moved that plane. Keys: 'upper'
is z > 0, 'lower' z < 0; packmol-memgen packs the FIRST '//' group at z < 0 (F526).
Every protein atom whose z falls inside a slab is projected onto the xy plane as a
disc of its Bondi van der Waals radius (Bondi 1964, J. Phys. Chem. 68, 441-451,
doi 10.1021/j100785a001: H 1.20, C 1.70, N 1.55, O 1.52, S 1.80 A); the area is the
union of the discs on a square grid of GRID A. The protein is made whole in xy by
the minimum image around its first atom (it must be smaller than half the box).

Usage: protein_area.py PRMTOP OUT_PREFIX TRAJ.nc [TRAJ.nc ...]
Writes OUT_PREFIX.dat (time, upper, lower) and OUT_PREFIX.json (mean, sd, g, sem, n).
Needs pytraj and numpy (env molechestra) and molechestra on PYTHONPATH.
"""
import json
import math
import sys
from pathlib import Path

#: Bondi 1964 (doi 10.1021/j100785a001), by atomic number.
BONDI = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 16: 1.80}
#: grid spacing (A): a quarter of the smallest radius difference that matters.
GRID = 0.25


def union_area(xy, radii, grid=GRID):
    """Area (A^2) of the union of discs, rasterised on a square grid."""
    import numpy as np
    if len(xy) == 0:
        return 0.0
    xy = np.asarray(xy, float)
    radii = np.asarray(radii, float)
    lo = xy.min(axis=0) - radii.max() - grid
    hi = xy.max(axis=0) + radii.max() + grid
    nx, ny = (np.ceil((hi - lo) / grid).astype(int) + 1)
    occ = np.zeros((nx, ny), bool)
    xs = lo[0] + grid * (np.arange(nx) + 0.5)
    ys = lo[1] + grid * (np.arange(ny) + 0.5)
    for (x, y), r in zip(xy, radii):
        i0, i1 = np.searchsorted(xs, [x - r, x + r])
        j0, j1 = np.searchsorted(ys, [y - r, y + r])
        dx = xs[i0:i1, None] - x
        dy = ys[None, j0:j1] - y
        occ[i0:i1, j0:j1] |= (dx * dx + dy * dy) <= r * r
    return float(occ.sum()) * grid * grid


def leaflet_areas(xyz, box, heads, lipid_idx, prot_idx, radii):
    """(upper, lower) protein cross-section (A^2) of one frame."""
    import numpy as np
    from molechestra.analysis.bilayer import _centre
    a, b, c = box[:3]
    z = xyz[:, 2]
    mid = _centre(list(z[lipid_idx]), c)

    def dz(v):
        d = v - mid
        return d - c * np.round(d / c)

    hz = dz(z[heads])
    top = hz[hz > 0].mean()
    bot = hz[hz <= 0].mean()
    p = xyz[prot_idx].copy()
    ref = p[0, :2]
    for k, L in ((0, a), (1, b)):
        p[:, k] -= L * np.round((p[:, k] - ref[k]) / L)
    pz = dz(p[:, 2])
    up = (pz > 0) & (pz <= top)
    low = (pz <= 0) & (pz >= bot)
    return (union_area(p[up, :2], radii[up]),
            union_area(p[low, :2], radii[low]))


def summary(values):
    from molechestra.analysis.bilayer import statistical_inefficiency
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / max(1, n - 1))
    g, _ = statistical_inefficiency(values)
    return {"mean": round(m, 1), "sd": round(sd, 1), "n_frames": n,
            "g": round(g, 2), "sem": round(sd * math.sqrt(g / n), 1)}


def main(argv):
    import numpy as np
    import pytraj as pt
    from molechestra import prmtop as prm
    from molechestra.analysis.bilayer import head_atoms
    from molechestra.membrane import lipid_residues, STEROLS
    from molechestra.resnames import BULK_SOLVENT
    top, prefix, trajs = Path(argv[1]), Path(argv[2]), argv[3:]
    names = prm.field(top, "ATOM_NAME")
    znum = [int(x) for x in prm.field(top, "ATOMIC_NUMBER")]
    labels, ptrs = prm.residue_labels(top), prm.residue_pointers(top)
    bounds = list(ptrs) + [len(names) + 1]
    resn = []
    for k, lab in enumerate(labels):
        resn += [lab.strip().upper()] * (bounds[k + 1] - bounds[k])
    lipids = {x.upper() for x in lipid_residues()} | set(STEROLS)
    solvent = {s.upper() for s in BULK_SOLVENT}
    heads = np.array([i for i in head_atoms(names, resn, lipids)
                      if names[i].strip().upper() == "P31"])
    lipid_idx = np.array([i for i, r in enumerate(resn) if r in lipids])
    prot_idx = np.array([i for i, r in enumerate(resn)
                         if r not in lipids and r not in solvent])
    missing = sorted({znum[i] for i in prot_idx} - set(BONDI))
    if missing:
        raise SystemExit(f"no Bondi radius for atomic numbers {missing}: "
                         "not guessed")
    radii = np.array([BONDI[znum[i]] for i in prot_idx])
    rows = []
    traj = pt.iterload(trajs, str(top))
    for fr in traj:
        up, low = leaflet_areas(fr.xyz, fr.box.values, heads, lipid_idx,
                                prot_idx, radii)
        rows.append((float(fr.time), up, low))
    with open(f"{prefix}.dat", "w") as f:
        f.write("# F568: protein cross-section per leaflet (A^2), "
                "Bondi vdW discs, grid %.2f A\n# time_ps upper lower\n" % GRID)
        for t, u, lo in rows:
            f.write(f"{t:.1f} {u:.1f} {lo:.1f}\n")
    out = {"prmtop": str(top), "trajectories": trajs,
           "protein_atoms": int(len(prot_idx)),
           "upper": summary([r[1] for r in rows]),
           "lower": summary([r[2] for r in rows]),
           "definition": __doc__.split("Usage:")[0].strip()}
    Path(f"{prefix}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("protein_atoms", "upper", "lower")}))


if __name__ == "__main__":
    main(sys.argv)
