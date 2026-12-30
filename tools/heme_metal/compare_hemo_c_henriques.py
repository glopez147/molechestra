"""Heme c charges of molechestra (MCPB.py + Psi4) against Henriques et al. 2013.

Reference: henriques2013_t2_mcfixed.json (Table 2, 'RESP MC Fixed Opt',
united atom). The apolar H of our all-atom charges are added to their carbon
before comparing (the meso H, HHA-HHD, are explicit in that table and are
kept). Only atoms present in both models with the same chemistry are
compared: the macrocycle, its methyls and the thioether carbons. Left out:
CAA/CAD (Henriques cut the propionates there) and the Cys and axial atoms
(other model and, for His/Met, other ligand).

usage: python compare_hemo_c_henriques.py <heme unit .mol2> <Fe unit .mol2>
       <reduced|oxidized>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MACROCYCLE = (["FE", "NA", "NB", "NC", "ND", "CHA", "CHB", "CHC", "CHD",
               "HHA", "HHB", "HHC", "HHD"]
              + [f"C{i}{r}" for r in "ABCD" for i in range(1, 5)]
              + ["CMA", "CMB", "CMC", "CMD", "CAB", "CBB", "CAC", "CBC"])


def read_mol2(path: Path) -> tuple[dict, list]:
    atoms, bonds, sec = {}, [], None
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            sec = line.strip()
            continue
        p = line.split()
        if sec == "@<TRIPOS>ATOM" and len(p) >= 9:
            atoms[int(p[0])] = (p[1], float(p[8]))
        elif sec == "@<TRIPOS>BOND" and len(p) >= 3:
            bonds.append((int(p[1]), int(p[2])))
    return atoms, bonds


def united(path: Path) -> dict[str, float]:
    atoms, bonds = read_mol2(path)
    q = {n: c for n, c in atoms.values()}
    for i, j in bonds:
        for h, c in ((i, j), (j, i)):
            hn, cn = atoms[h][0], atoms[c][0]
            if hn.startswith("H") and not hn.startswith("HH") and \
                    cn.startswith("C"):
                q[cn] += q.pop(hn, 0.0)
    return q


def main(heme_mol2: str, fe_mol2: str, state: str) -> None:
    ref = json.loads((HERE / "henriques2013_t2_mcfixed.json").read_text())
    col = ref["columns"].index(state)
    ours = united(Path(heme_mol2))
    ours.update({n: c for n, c in read_mol2(Path(fe_mol2))[0].values()})
    rows = [(n, ours[n], ref["charges"][n][col]) for n in MACROCYCLE
            if n in ours and n in ref["charges"]]
    d = [a - b for _, a, b in rows]
    for n, a, b in rows:
        print(f"{n:5} {a:8.3f} {b:8.3f} {a - b:+8.3f}")
    rms = math.sqrt(sum(x * x for x in d) / len(d))
    worst = max(rows, key=lambda r: abs(r[1] - r[2]))
    print(f"n = {len(d)} atoms; RMS = {rms:.3f} e; mean signed "
          f"{sum(d) / len(d):+.3f} e; largest {worst[0]} "
          f"{worst[1] - worst[2]:+.3f} e")


if __name__ == "__main__":
    main(*sys.argv[1:4])
