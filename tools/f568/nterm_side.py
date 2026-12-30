#!/usr/bin/env python3
"""z of the first and last CA of each chain relative to the bilayer centre of a
packed system PDB. Centre = midpoint of the two P31 planes (mean z of the P31 of
each leaflet), as check_sa126.py: the pooled P31 mean moves towards the leaflet
with more phosphates (F811). Usage: nterm_side.py SYSTEM.pdb"""
import sys


def depths(path):
    ca, p31 = {}, []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name, res = line[12:16].strip(), line[17:21].strip()
        z = float(line[46:54])
        if name == "P31":
            p31.append(z)
        elif name == "CA" and res not in ("PC", "PE", "PS", "CHL", "PA", "OL"):
            ca.setdefault(line[21], []).append((int(line[22:26]), z))
    pooled = sum(p31) / len(p31)
    up = [z for z in p31 if z > pooled]
    low = [z for z in p31 if z <= pooled]
    mid = (sum(up) / len(up) + sum(low) / len(low)) / 2
    return {"mid": mid, "pooled": pooled, "n_up": len(up), "n_low": len(low),
            "chains": {c: [(n, z - mid) for n, z in sorted(v)] for c, v in ca.items()}}


def main():
    r = depths(sys.argv[1])
    print(f"bilayer mid z {r['mid']:.2f} (pooled P31 mean {r['pooled']:.2f}), "
          f"n P31 upper {r['n_up']} lower {r['n_low']}")
    for ch, v in r["chains"].items():
        print(f"chain {ch!r}: first res {v[0][0]} dz {v[0][1]:+.1f}; "
              f"last res {v[-1][0]} dz {v[-1][1]:+.1f}; n CA {len(v)}")


if __name__ == "__main__":
    main()
