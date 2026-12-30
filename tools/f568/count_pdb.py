#!/usr/bin/env python3
"""Head atoms per leaflet in a packed bilayer PDB (P31 of PC/PE/PS, O1 of CHL),
split at the mean z of all head atoms. Usage: count_pdb.py BILAYER.pdb"""
import sys
from collections import Counter

rows = []
for line in open(sys.argv[1]):
    if not line.startswith(("ATOM", "HETATM")):
        continue
    name, res = line[12:16].strip(), line[17:21].strip()
    if (name == "P31" and res in ("PC", "PE", "PS")) or (name == "O1" and res == "CHL"):
        rows.append((res, float(line[46:54])))
mid = sum(z for _, z in rows) / len(rows)
print("mid z", round(mid, 2))
print("upper", dict(Counter(r for r, z in rows if z > mid)))
print("lower", dict(Counter(r for r, z in rows if z <= mid)))
