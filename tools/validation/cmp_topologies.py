#!/usr/bin/env python3
"""Compares two AMBER topologies (prmtop) parameter by parameter with ParmEd.

Usage: python3 cmp_topologies.py A.prmtop B.prmtop

Meant for PROJECT.md §14.3 ("single-point energy against tleap by hand"):
the same system built by molechestra and by a minimal leap.in has to give the
same topology. It compares, in the same atom order:
  - name, residue, type, charge, mass, Rmin/eps, GB radius, atomic number;
  - the LJ table (ACOEF/BCOEF) for each pair of atom classes present;
  - bonds, angles and dihedrals (with SCEE/SCNB) as sets with their parameter;
  - the %FLAG sections present in one and not in the other, and POINTERS.
It does not judge: it prints how many differences there are and the first of each kind.
"""
import sys
from collections import Counter

import parmed as pmd


def lj(parm, i):
    nt = parm.ptr("ntypes")
    return parm.parm_data["ATOM_TYPE_INDEX"][i] - 1, nt


def acoef(parm, ti, tj):
    nt = parm.ptr("ntypes")
    idx = parm.parm_data["NONBONDED_PARM_INDEX"][nt * ti + tj] - 1
    if idx < 0:  # 10-12 (not used in ff14SB/GAFF2)
        return ("HB", idx)
    return (parm.parm_data["LENNARD_JONES_ACOEF"][idx],
            parm.parm_data["LENNARD_JONES_BCOEF"][idx])


def bond_keys(s):
    return {tuple(sorted((b.atom1.idx, b.atom2.idx))): (b.type.k, b.type.req) for b in s.bonds}


def angle_keys(s):
    out = {}
    for a in s.angles:
        k = (a.atom1.idx, a.atom2.idx, a.atom3.idx)
        out[min(k, k[::-1])] = (a.type.k, a.type.theteq)
    return out


def dihedral_keys(s):
    out = Counter()
    for d in s.dihedrals:
        k = (d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx)
        k = min(k, k[::-1])
        t = d.type
        out[(k, d.improper, d.ignore_end, round(t.per, 4), round(t.phi_k, 6),
             round(t.phase, 4), round(t.scee, 4), round(t.scnb, 4))] += 1
    return out


def compare_dict(name, da, db, tol=1e-6, nmax=5):
    only_a = set(da) - set(db)
    only_b = set(db) - set(da)
    different = [k for k in set(da) & set(db)
                 if any(abs(x - y) > tol for x, y in zip(da[k], db[k]))]
    print(f"{name}: A={len(da)} B={len(db)} | only in A={len(only_a)} only in B={len(only_b)} "
          f"| different parameter={len(different)}")
    for k in list(only_a)[:nmax]:
        print(f"   only A {k} {da[k]}")
    for k in list(only_b)[:nmax]:
        print(f"   only B {k} {db[k]}")
    for k in different[:nmax]:
        print(f"   different {k}: A={da[k]} B={db[k]}")
    return len(only_a) + len(only_b) + len(different)


def main(fa, fb):
    a, b = pmd.load_file(fa), pmd.load_file(fb)
    print(f"A = {fa}\nB = {fb}")
    print(f"atoms A={len(a.atoms)} B={len(b.atoms)} | residues A={len(a.residues)} B={len(b.residues)}")
    ra = Counter(r.name for r in a.residues)
    rb = Counter(r.name for r in b.residues)
    if ra != rb:
        print("   different residue count:", {k: (ra[k], rb[k]) for k in set(ra) | set(rb) if ra[k] != rb[k]})
    fa_, fb_ = set(a.parm_data), set(b.parm_data)
    print(f"%FLAG only in A: {sorted(fa_ - fb_)} | only in B: {sorted(fb_ - fa_)}")
    pa, pb = a.parm_data["POINTERS"], b.parm_data["POINTERS"]
    difp = [(i, pa[i], pb[i]) for i in range(min(len(pa), len(pb))) if pa[i] != pb[i]]
    print(f"different POINTERS (index, A, B): {difp}")
    print(f"IFBOX A={a.ptr('ifbox')} B={b.ptr('ifbox')} | box A={a.box} B={b.box}")
    total = 0
    if len(a.atoms) != len(b.atoms):
        print("different number of atoms: no atom-by-atom comparison")
        return 1
    fields = {"name": [], "residue": [], "type": [], "Z": []}
    dq = dm = dr = dlj = 0.0
    for x, y in zip(a.atoms, b.atoms):
        for c, (u, v) in {"name": (x.name, y.name), "residue": (x.residue.name, y.residue.name),
                          "type": (x.type, y.type), "Z": (x.atomic_number, y.atomic_number)}.items():
            if u != v:
                fields[c].append((x.idx, u, v))
        dq = max(dq, abs(x.charge - y.charge))
        dm = max(dm, abs(x.mass - y.mass))
        dr = max(dr, abs(x.solvent_radius - y.solvent_radius), abs(x.screen - y.screen))
        dlj = max(dlj, abs(x.rmin - y.rmin), abs(x.epsilon - y.epsilon))
    for c, v in fields.items():
        print(f"atom by atom, different {c}: {len(v)} {v[:5]}")
        total += len(v)
    qa = sum(x.charge for x in a.atoms)
    qb = sum(x.charge for x in b.atoms)
    print(f"max |dq| = {dq:.2e} e | total charge A={qa:.6f} B={qb:.6f}")
    print(f"max |dmass| = {dm:.2e} | max |dGB radius/screen| = {dr:.2e} | max |dRmin|,|deps| = {dlj:.2e}")
    # LJ table per pair of classes present in the system
    classes = sorted({(lj(a, i)[0], lj(b, i)[0]) for i in range(len(a.atoms))})
    nlj = 0
    maxrel = 0.0
    for ia, ib in classes:
        for ja, jb in classes:
            ca, cb = acoef(a, ia, ja), acoef(b, ib, jb)
            if ca[0] == "HB" or cb[0] == "HB":
                nlj += ca != cb
                continue
            rel = max(abs(u - v) / max(abs(u), 1e-30) for u, v in zip(ca, cb))
            maxrel = max(maxrel, rel)
            nlj += rel > 1e-6
    print(f"LJ table: {len(classes)} classes, pairs with |dA|/A or |dB|/B > 1e-6: {nlj} (max rel {maxrel:.1e})")
    total += nlj
    total += compare_dict("bonds", bond_keys(a), bond_keys(b))
    total += compare_dict("angles", angle_keys(a), angle_keys(b))
    da, db = dihedral_keys(a), dihedral_keys(b)
    only_a, only_b = da - db, db - da
    print(f"dihedrals (term by term, with SCEE/SCNB): A={sum(da.values())} B={sum(db.values())} "
          f"| only A={sum(only_a.values())} only B={sum(only_b.values())}")
    for k in list(only_a)[:5]:
        print("   only A", k)
    for k in list(only_b)[:5]:
        print("   only B", k)
    total += sum(only_a.values()) + sum(only_b.values())
    print(f"SUMMARY: {total} topology differences (not counting POINTERS/FLAG)")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
