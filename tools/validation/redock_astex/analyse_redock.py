#!/usr/bin/env python3
"""Table and statistics of the redocking against the crystal.

Reads the redock.json that `molechestra redock` left in each system and summarises:
  * symmetric RMSD (RDKit CalcRMS, no superposition) of the top-1 pose and of
    the best of the N returned poses;
  * success rate (RMSD <= 2.0 A, the threshold of Hartshorn et al. 2007 and the
    molechestra default, redock.SUCCESS_THRESHOLD) with a 95 % Wilson interval;
  * median RMSD.

Usage: analyse_redock.py [--exclude PDB,PDB] <variant_dir> [...]
       --exclude (alias --excluir): entries that do not count in the rates
       (they stay in the table and in tabla_rmsd.csv). Since F144: 1GPK and
       1OF6, whose SMILES is the enantiomer of the crystal ligand.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

THRESHOLD = 2.0
Z = 1.959963984540054          # standard normal, 95 % two-sided


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson (score) interval at 95 % for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def one(d: Path) -> dict | None:
    rj = d / "redock.json"
    if not rj.exists():
        return None
    r = json.loads(rj.read_text())
    poses = r.get("poses", [])
    row = {
        "pdb": d.name,
        "n_poses": len(poses),
        "rmsd_top1": r["rmsd_pose1"],
        "rmsd_mejor": r["mejor_rmsd"],
        "pose_mejor": r["mejor_pose"],
        "acierta_top1": r["acierta_en_pose1"],
        "acierta_mejor": r["acierta_en_alguna"],
        "afinidad_top1": poses[0].get("afinidad") if poses else None,
    }
    de = d / "dock_energies.json"
    if de.exists():
        e = json.loads(de.read_text())
        row["box"] = ",".join(str(round(float(b), 1))
                               for b in (e.get("box") or []))
        row["centro"] = ",".join(f"{float(c):.2f}"
                                  for c in (e.get("center") or []))
        conv = e.get("convergence") or {}
        row["convergencia"] = conv.get("verdict") or conv.get("veredicto")
        row["exhaustiveness"] = (e.get("params") or {}).get("exhaustiveness")
        row["runs"] = (e.get("params") or {}).get("runs")
        row["seed"] = (e.get("params") or {}).get("seed")
    return row


def summary(rows: list[dict], label: str) -> None:
    n = len(rows)
    k1 = sum(1 for f in rows if f["rmsd_top1"] <= THRESHOLD)
    kb = sum(1 for f in rows if f["rmsd_mejor"] <= THRESHOLD)
    lo1, hi1 = wilson(k1, n)
    lob, hib = wilson(kb, n)
    med1 = statistics.median(f["rmsd_top1"] for f in rows)
    medb = statistics.median(f["rmsd_mejor"] for f in rows)
    print(f"\n### {label}  (n = {n}, threshold {THRESHOLD:.1f} A)")
    print(f"top-1      : {k1}/{n} = {100 * k1 / n:.1f} %  "
          f"Wilson 95% CI [{100 * lo1:.1f}, {100 * hi1:.1f}] %")
    print(f"best-of-N  : {kb}/{n} = {100 * kb / n:.1f} %  "
          f"Wilson 95% CI [{100 * lob:.1f}, {100 * hib:.1f}] %")
    print(f"median RMSD top-1 = {med1:.2f} A | best = {medb:.2f} A")
    q = sorted(f["rmsd_top1"] for f in rows)
    npos = sorted(f["n_poses"] for f in rows)
    print(f"poses returned per system: min {npos[0]}, median "
          f"{npos[len(npos) // 2]}, max {npos[-1]}")
    print(f"RMSD top-1: min {q[0]:.2f}  Q1 {q[len(q) // 4]:.2f}  "
          f"Q3 {q[3 * len(q) // 4]:.2f}  max {q[-1]:.2f}")


def main(argv: list[str]) -> int:
    exclude: set[str] = set()
    args = list(argv[1:])
    if args and args[0] in ("--exclude", "--excluir"):
        exclude = {x.strip().upper() for x in args[1].split(",") if x.strip()}
        args = args[2:]
    for base in args:
        b = Path(base)
        rows = [x for x in (one(d) for d in sorted(b.iterdir()) if d.is_dir())
                if x]
        if not rows:
            print(f"{b}: no redock.json")
            continue
        cols = ["pdb", "rmsd_top1", "rmsd_mejor", "pose_mejor", "n_poses",
                "acierta_top1", "acierta_mejor", "afinidad_top1", "box",
                "centro", "convergencia", "exhaustiveness", "runs", "seed"]
        with open(b / "tabla_rmsd.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\n===== {b}")
        print(f"{'PDB':6} {'top1':>6} {'best':>6} {'#':>3} {'npose':>5} "
              f"{'aff':>7}  box")
        for f in rows:
            print(f"{f['pdb']:6} {f['rmsd_top1']:6.2f} {f['rmsd_mejor']:6.2f} "
                  f"{f['pose_mejor']:3d} {f['n_poses']:5d} "
                  f"{(f['afinidad_top1'] or 0):7.2f}  {f.get('box', '')}")
        left_out = sorted(f["pdb"] for f in rows if f["pdb"] in exclude)
        if left_out:
            print(f"excluded from the rates ({len(left_out)}): "
                  f"{', '.join(left_out)}")
        summary([f for f in rows if f["pdb"] not in exclude], b.name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
