#!/usr/bin/env python3
"""F310 (open, not blocking): does the open cubane of the F3S move its environment?
From ~/scratch_fes/f299/md: python3 ../f310_environment.py   (1 thread: OMP_NUM_THREADS=1)

The environment of each cluster = heavy atoms of the protein residues with some heavy atom
<= 6 A from an atom of the cluster IN THE CRYSTAL (SYS.inpcrd); the list is fixed once here (a
cpptraj distance mask is NOT used, because it is re-evaluated per frame). The SG bonded to an Fe
are measured apart. The WHOLE frame is fitted on the CA of the protein and the RMSD is measured
without re-fitting (displacement in the frame of the protein) and with a local fit (internal
deformation).
Same calculation for the F3S (package fe3s4-ox-mcpb) and the SF4 (fe4s4-swart, the yardstick of F311).
The 6 A cut-off is our choice (the reviewer proposed it), it does not come from a source.
"""
import subprocess
import sys

import numpy as np
import parmed as pmd

CUT = 6.0
top = pmd.load_file("SYS.prmtop", "SYS.inpcrd")
xyz = top.coordinates
SKIP = {"WAT", "HOH", "Na+", "Cl-", "NA", "CL"}


def cluster_res(fe_count):
    out = [r for r in top.residues if sum(a.element == 26 for a in r.atoms) == fe_count]
    assert len(out) == 1, (fe_count, [r.name for r in out])
    return out[0]


def env(res):
    cl = np.array([xyz[a.idx] for a in res.atoms])
    fes = {a.idx for a in res.atoms if a.element == 26}
    sg = sorted({b.atom2.idx if b.atom1.idx in fes else b.atom1.idx for b in top.bonds
                 if (b.atom1.idx in fes) != (b.atom2.idx in fes)
                 and top.atoms[b.atom2.idx if b.atom1.idx in fes else b.atom1.idx].residue is not res})
    near = []
    for r in top.residues:
        if r is res or r.name in SKIP or any(a.element == 26 for a in r.atoms):
            continue
        heavy = [a.idx for a in r.atoms if a.element > 1]
        if not heavy:
            continue
        d = np.linalg.norm(xyz[heavy][:, None, :] - cl[None, :, :], axis=2).min()
        if d <= CUT:
            near.append(r)
    atoms = [a.idx + 1 for r in near for a in r.atoms if a.element > 1]
    return near, atoms, [i + 1 for i in sg]


def mask(ids):
    return "@" + ",".join(map(str, ids))


f3s, sf4 = cluster_res(3), cluster_res(4)
sets = {}
for tag, res in (("f3s", f3s), ("sf4", sf4)):
    near, atoms, sg = env(res)
    sets[tag] = (atoms, sg)
    print(f"{tag}: residue {res.name}{res.idx + 1}; environment {len(near)} residues, {len(atoms)} heavy "
          f"atoms; bonded SG {len(sg)}: {[top.atoms[i - 1].residue.name + str(top.atoms[i - 1].residue.idx + 1) for i in sg]}")
inter = set(sets["f3s"][0]) & set(sets["sf4"][0])
print(f"atoms shared between the two environments: {len(inter)}")

rows = []
for rep in ("rep1", "rep2", "rep3"):
    out = f"f310_env_{rep}.dat"
    lines = ["parm SYS.prmtop", f"trajin {rep}/md.nc", "reference SYS.inpcrd [xtal]",
             "rms fitca @CA ref [xtal]"]
    for tag, (atoms, sg) in sets.items():
        lines += [f"rms {tag}_env_nofit {mask(atoms)} ref [xtal] nofit out {out}",
                  f"rms {tag}_env_fit {mask(atoms)} ref [xtal] out {out}",
                  f"rms {tag}_sg_nofit {mask(sg)} ref [xtal] nofit out {out}"]
    lines.append("run")
    open(f"f310_env_{rep}.cpptraj", "w").write("\n".join(lines) + "\n")
    r = subprocess.run(["cpptraj", "-i", f"f310_env_{rep}.cpptraj"], capture_output=True, text=True)
    open(f"f310_env_{rep}.log", "w").write(r.stdout + r.stderr)
    if r.returncode != 0 or "Error" in r.stdout + r.stderr:
        sys.exit(f"cpptraj failed on {rep} (rc={r.returncode}); see f310_env_{rep}.log")
    with open(out) as fh:
        head = fh.readline().split()[1:]
        data = np.loadtxt(fh)[:, 1:]
    rows.append((rep, head, data))

head = rows[0][1]
with open("f310_env_summary.txt", "w") as fh:
    def w(s=""):
        print(s)
        fh.write(s + "\n")
    w(f"F310: RMSD of the environment (<= {CUT} A in the crystal, heavy atoms) against the 6FDR crystal, A")
    w("global fit on CA; *_nofit = displacement in the frame of the protein; *_fit = local fit")
    w(f"n = {rows[0][2].shape[0]} frames per replica, 3 replicas; the mean of each replica is given, and "
      "mean +- SD between replicas")
    for j, col in enumerate(head):
        m = [d[:, j].mean() for _, _, d in rows]
        w(f"{col:16s} " + "  ".join(f"{x:.3f}" for x in m) + f"   -> {np.mean(m):.3f} ± {np.std(m, ddof=1):.3f}")
print("rc=0")
