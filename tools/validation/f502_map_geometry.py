"""Does a cofactor atom map produce a sane geometry? (F502/F503)

A map ('prep_name pdb_name' per heavy atom) can pass the NAME check of F501
and still be wrong: two riboses, or two primed oxygens, could be swapped. The
names would all exist and the molecule would come out deformed without a word.

This checks the map GEOMETRICALLY, with no AmberTools:

  1. it rebuilds the unit of the .prep from its Z-matrix (the LOOP closures
     included) to know which heavy atoms are BONDED;
  2. it applies the map to a real structure (or to the ideal coordinates of a
     CCD component written as a PDB) and measures every one of those bonds:
     any of them outside 1.15-1.90 A means the map crosses two atoms;
  3. it looks for non-bonded pairs closer than 1.9 A (the same crossing seen
     from the other side);
  4. for every sp3 carbon (type CT) with three or more heavy neighbours it
     compares the SIGN of the signed volume in the .prep and in the structure:
     a swap between two equivalent branches changes that sign and nothing
     else.

Usage:
    python3 tools/validation/f502_map_geometry.py \
        molechestra/cofactors/published/nad-ryde/nadp+.prep NPD \
        molechestra/cofactors/nadph.map 1RA2.pdb NAP [CHAIN]

Written for the scientific review of 2026-12-06, which ran it on 1RA2 and on
the ideal coordinates of NAP, NDP, NAD and NAI: 48-52 bonds in 1.215-1.720 A,
no non-bonded pair under 1.9 A and the eight CT centres with the same sign.
"""
from __future__ import annotations

import math
import re
import sys

import numpy as np


def prep_unit(path: str, unit: str):
    """Atoms (Z-matrix) and LOOP closures of `unit` in an AMBER .prep."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    start = next(k for k, ln in enumerate(lines)
                 if re.match(rf"^\s*{re.escape(unit)}\s+INT", ln))
    atoms, k = [], start + 3
    while lines[k].strip():
        t = lines[k].split()
        atoms.append(dict(idx=int(t[0]), name=t[1], type=t[2], na=int(t[4]),
                          nb=int(t[5]), nc=int(t[6]), r=float(t[7]),
                          a=float(t[8]), d=float(t[9])))
        k += 1
    loops = []
    while k < len(lines) and lines[k].strip() != "DONE":
        if lines[k].strip() == "LOOP":
            k += 1
            while lines[k].strip():
                loops.append(tuple(lines[k].split()))
                k += 1
        k += 1
    return atoms, loops


def zmatrix_to_cartesian(atoms) -> dict:
    X: dict[int, np.ndarray] = {}
    for a in atoms:
        i = a["idx"]
        if i == 1:
            X[i] = np.zeros(3)
            continue
        if i == 2:
            X[i] = np.array([a["r"], 0.0, 0.0])
            continue
        if i == 3:
            X[i] = np.array([-a["r"] * math.cos(math.radians(a["a"])) + X[2][0],
                             a["r"] * math.sin(math.radians(a["a"])), 0.0])
            continue
        A, B, C = X[a["na"]], X[a["nb"]], X[a["nc"]]
        r, th, ph = a["r"], math.radians(a["a"]), math.radians(a["d"])
        bc = A - B
        bc /= np.linalg.norm(bc)
        n = np.cross(B - C, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        d = np.array([-r * math.cos(th), r * math.sin(th) * math.cos(ph),
                      r * math.sin(th) * math.sin(ph)])
        X[i] = A + d[0] * bc + d[1] * m + d[2] * n
    return X


def read_map(path: str) -> dict:
    tok: list[str] = []
    for line in open(path, encoding="utf-8"):
        tok += line.split("#", 1)[0].split()
    return dict(zip(tok[0::2], tok[1::2]))


def main(argv) -> int:
    prep, unit, mapf, pdb, resn = argv[1:6]
    chain = argv[6] if len(argv) > 6 else "A"
    atoms, loops = prep_unit(prep, unit)
    X = zmatrix_to_cartesian(atoms)
    byidx = {a["idx"]: a for a in atoms}
    name2idx = {a["name"]: a["idx"] for a in atoms}
    heavy = [a for a in atoms
             if a["type"] != "DU" and not a["name"].startswith("H")]
    bonds = set()
    for a in heavy:
        p = byidx[a["na"]]
        if p["type"] != "DU" and not p["name"].startswith("H"):
            bonds.add(tuple(sorted((a["name"], p["name"]))))
    for pair in loops:
        bonds.add(tuple(sorted(pair)))

    mp = read_map(mapf)
    print(f"heavy atoms in the unit: {len(heavy)} | pairs in the map: "
          f"{len(mp)}")
    print("  heavy atoms NOT in the map:",
          [a["name"] for a in heavy if a["name"] not in mp] or "none")
    print("  names of the map that the unit does not have:",
          [n for n in mp if n not in name2idx] or "none")

    crys = {}
    for line in open(pdb, encoding="utf-8", errors="replace"):
        if (line[:6] in ("HETATM", "ATOM  ") and line[17:20].strip() == resn
                and (line[21] == chain or chain == "*")):
            crys[line[12:16].strip()] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    C = {n: crys[mp[n]] for n in mp if mp[n] in crys}
    print(f"mapped atoms present in the structure: {len(C)}")

    bad, lens = [], []
    for b in sorted(bonds):
        if b[0] in C and b[1] in C:
            d = float(np.linalg.norm(C[b[0]] - C[b[1]]))
            lens.append(d)
            if not 1.15 < d < 1.90:
                bad.append((b, round(d, 3)))
    print(f"bonds measured: {len(lens)} | range "
          f"{min(lens):.3f}-{max(lens):.3f} A | out of 1.15-1.90: "
          f"{bad or 'none'}")

    names = list(C)
    close = []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            pair = tuple(sorted((names[x], names[y])))
            if pair in bonds:
                continue
            d = float(np.linalg.norm(C[names[x]] - C[names[y]]))
            if d < 1.9:
                close.append((pair, round(d, 3)))
    print("non-bonded pairs under 1.9 A:", close or "none")

    nb: dict[str, list[str]] = {}
    for b in bonds:
        nb.setdefault(b[0], []).append(b[1])
        nb.setdefault(b[1], []).append(b[0])
    print("sign of the signed volume at the CT centres (prep / structure):")
    ok = True
    for c, ns in sorted(nb.items()):
        if len(ns) < 3 or byidx[name2idx[c]]["type"] != "CT":
            continue
        three = sorted(ns)[:3]
        if not all(n in C for n in three) or c not in C:
            continue

        def vol(P, centre=c, around=three):
            v = [P[n] - P[centre] for n in around]
            return float(np.dot(v[0], np.cross(v[1], v[2])))

        sp = np.sign(vol({n: X[name2idx[n]] for n in [c] + three}))
        sc = np.sign(vol(C))
        same = sp == sc
        ok = ok and same
        print(f"   {c} {three}: {int(sp)} / {int(sc)} "
              f"{'OK' if same else 'MISMATCH'}")
    return 0 if (not bad and not close and ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
