"""Derived Fe-S bonds of a package against the published ones (F260).

The published values are those of Table S1 of the Supporting Information of
A. T. P. Carvalho, M. Swart, J. Chem. Inf. Model. 54 (2014) 613-620,
doi:10.1021/ci400718m (Kr in kcal/mol/A^2, req in A), copied by hand from the
SI PDF on 2026-11-23. Their types (paper, Table 3): S1 = Cys S, S2 = sulfide
bound to two Fe, S3 = sulfide bound to three Fe; F2/FA/FB = Fe(III), FR/FC =
Fe(II). The Fe of our model are not matched one by one to theirs (the paper
does not say which Fe of its model each type is): the comparison is by class of
bond (Fe-SCys, Fe-mu2 S, Fe-mu3 S), range against range.

Usage: python3 compare_table_s1.py <package dir> [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

#: SI Table S1: (bond, Kr, req) per cluster state
TABLE_S1 = {
    ("FES", "ox"): [("F2-S2", 88.2, 2.21), ("F2-S1", 63.3, 2.32)],
    ("FES", "red"): [("F2-S2", 52.6, 2.29), ("FR-S2", 90.1, 2.21),
                     ("F2-S1", 39.3, 2.34), ("FR-S1", 46.1, 2.38)],
    ("F3S", "ox"): [("FA-S2", 80.7, 2.22), ("FA-S3", 63.0, 2.28),
                    ("FB-S2", 104.5, 2.19), ("FB-S3", 66.6, 2.26),
                    ("FA-S1", 82.0, 2.25), ("FB-S1", 82.0, 2.25)],
    ("F3S", "red"): [("FA-S2", 68.5, 2.27), ("FA-S3", 52.5, 2.33),
                     ("FC-S2", 79.0, 2.24), ("FC-S3", 64.0, 2.27),
                     ("FA-S1", 56.2, 2.35), ("FC-S1", 68.9, 2.32)],
}
CLASS_OF_PAPER_S = {"S1": "Fe-SCys", "S2": "Fe-mu2 S", "S3": "Fe-mu3 S"}


def bonds(frcmod: Path) -> dict:
    out, sec = {}, None
    for line in frcmod.read_text().splitlines():
        s = line.strip()
        if s in ("MASS", "BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "NONB"):
            sec = s
            continue
        if sec == "BOND" and len(line) > 5 and line[2] == "-":
            a, b = line[:2].strip(), line[3:5].strip()
            k, r = (float(x) for x in line[5:].split()[:2])
            out[frozenset((a, b))] = (k, r)
    return out


def main(pkgs: list[str]) -> int:
    for p in map(Path, pkgs):
        site = json.loads((p / "site.json").read_text())
        frc = bonds(p / site["frcmod"][0])
        mol2 = (p / f"{site['unit']}.mol2").read_text().splitlines()
        types, inside = {}, False
        for line in mol2:
            if line.startswith("@<TRIPOS>"):
                inside = line.strip() == "@<TRIPOS>ATOM"
                continue
            q = line.split()
            if inside and len(q) >= 6:
                types[q[1]] = q[5]
        # how many Fe each sulfide is bound to (from the r0 table)
        n_fe = {}
        for pair in site["fe_s_r0"]:
            n_fe[pair.split("-")[1]] = n_fe.get(pair.split("-")[1], 0) + 1
        ours: dict[str, list] = {}
        for pair in site["fe_s_r0"]:
            fe, s = pair.split("-")
            k, r = frc[frozenset((types[fe], types[s]))]
            cls = "Fe-mu2 S" if n_fe[s] == 2 else "Fe-mu3 S"
            ours.setdefault(cls, []).append((pair, k, r))
        for c in site["cys"]:
            fe_t = types[c["fe"]]
            k, r = frc[frozenset((fe_t, c["type"]))]
            ours.setdefault("Fe-SCys", []).append(
                (f"{c['fe']}-SG({c['unit']})", k, r))
        paper: dict[str, list] = {}
        for bond, k, r in TABLE_S1[(site["cluster"], site["state"])]:
            paper.setdefault(CLASS_OF_PAPER_S[bond.split("-")[1]], []).append(
                (bond, k, r))
        print(f"== {p.name} ({site['cluster']} {site['state']})")
        for cls in ("Fe-mu2 S", "Fe-mu3 S", "Fe-SCys"):
            if cls not in ours and cls not in paper:
                continue
            o = ours.get(cls, [])
            pp = paper.get(cls, [])
            print(f"  {cls}:")
            for name, k, r in o:
                print(f"    ours  {name:<16} k {k:7.1f}  r0 {r:.3f}")
            for name, k, r in pp:
                print(f"    paper {name:<16} k {k:7.1f}  r0 {r:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
