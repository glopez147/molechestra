#!/usr/bin/env python3
"""RMSD between the poses of two dock_out.pdbqt (PROJECT.md §14.3, reproducibility).

No alignment (the poses are in the receptor frame), heavy atoms only,
same atom order. For each pose of A it gives the RMSD to the pose of the same
rank in B and to the closest one in B.
Usage: rmsd_poses_pdbqt.py A.pdbqt B.pdbqt
"""
import sys

import numpy as np


def read_poses(f):
    poses, cur = [], []
    for line in open(f):
        if line.startswith("MODEL"):
            cur = []
        elif line.startswith(("ATOM", "HETATM")):
            el = line[77:79].strip()
            if el not in ("H", "HD"):
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                cur.append((line[12:16].strip(), xyz))
        elif line.startswith("ENDMDL"):
            poses.append(cur)
    return poses


def main(fa, fb):
    A, B = read_poses(fa), read_poses(fb)
    names = [n for n, _ in A[0]]
    assert all([n for n, _ in p] == names for p in A + B), "different atom order"
    XA = np.array([[c for _, c in p] for p in A])
    XB = np.array([[c for _, c in p] for p in B])
    R = np.sqrt(((XA[:, None] - XB[None]) ** 2).sum(-1).mean(-1))
    print("heavy atoms:", names, " n poses:", len(A), len(B))
    for i in range(len(A)):
        j = int(R[i].argmin())
        print(f"pose A #{i+1}: RMSD to B #{i+1} = {R[i, i]:.3f} A; closest B #{j+1} = {R[i, j]:.3f} A")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
