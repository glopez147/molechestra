#!/usr/bin/env python3
"""Docking of the battery base run with different numbers of threads (Vina cpu=N).

Same parameters as `--dock-preset screen` on crambin (centre 9,10,7,
box 20 A, exhaustiveness 8, 9 poses, seed 42). Only prints: writes no files.
Usage: vina_threads.py receptor.pdbqt lig.pdbqt 1,4,24
"""
import hashlib
import sys

from vina import Vina


def main(rec, lig, cpus):
    for cpu in cpus:
        v = Vina(sf_name="vina", cpu=cpu, seed=42, verbosity=0)
        v.set_receptor(rec)
        v.set_ligand_from_file(lig)
        v.compute_vina_maps(center=[9.0, 10.0, 7.0], box_size=[20.0, 20.0, 20.0], spacing=0.375)
        v.dock(exhaustiveness=8, n_poses=9, min_rmsd=1.0)
        e = v.energies(n_poses=9, energy_range=3.0)[:, 0]
        s = v.poses(n_poses=9, energy_range=3.0)
        md5 = hashlib.md5(s.encode()).hexdigest()[:8]
        print(f"cpu={cpu:3d} affinities={[round(x, 3) for x in e]} md5poses={md5}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
