#!/usr/bin/env python3
"""Success rates of a redocking under the PoseBusters criterion.

Criterion (Buttenschoen, Morris, Deane, *Chem. Sci.* 2024, 15, 3130,
doi:10.1039/d3sc04185a): a prediction counts as good if it has
RMSD <= 2 A against the crystal **AND** is "PB-valid", that is, it passes ALL
the PoseBusters checks (chemical validity, intramolecular validity -bond
lengths and angles, planarity, internal clashes, energy ratio- and
intermolecular validity -minimum distance and volume overlap with protein,
cofactors and waters-).

Published reference for AutoDock Vina on the Astex Diverse Set (85 complexes,
cubic box of 25 A centred on the geometric centre of the heavy atoms of the
crystal ligand, Table 3 of the paper): **58 % RMSD <= 2 A** and
**56 % RMSD <= 2 A and PB-valid** (percentages from Fig. 2 / the paper text).

The 95 % confidence interval is Wilson's (score), the one that corresponds to a
binomial proportion with small n.

Usage: analyse_pb.py [--exclude PDB,PDB] [--output FILE] <variant_dir> [...]
       each <variant_dir> has pb_top1.csv, pb_best.csv and */redock.json
       optional: <variant_dir>/plan_estratos.csv with columns pdb,estrato
       --exclude (alias --excluir): entries that do not count in the rates
       (they stay in the table, marked EXCLUDED). Since F144: 1GPK and 1OF6,
       whose SMILES is the enantiomer of the crystal ligand.
       --output (alias --salida): summary file (default RESUMEN.txt, which is
       OVERWRITTEN).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

RMSD_COL = "rmsd_≤_2å"
#: PoseBusters checks that define PB-valid (all the tests of the report except
#: the RMSD one, which is the success criterion and is counted apart)
CHECKS = [
    "mol_pred_loaded", "mol_true_loaded", "mol_cond_loaded", "sanitization",
    "inchi_convertible", "all_atoms_connected", "no_radicals",
    "molecular_formula", "molecular_bonds", "double_bond_stereochemistry",
    "tetrahedral_chirality", "bond_lengths", "bond_angles",
    "internal_steric_clash", "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness", "double_bond_flatness",
    "internal_energy", "protein-ligand_maximum_distance",
    "minimum_distance_to_protein", "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors", "minimum_distance_to_waters",
    "volume_overlap_with_protein", "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors", "volume_overlap_with_waters",
]


def wilson(k: int, n: int, z: float = 1.959963985):
    """Wilson 95 % CI for k successes in n trials, in %."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    pct = 100 * k / n if n else float("nan")
    return f"{k}/{n} = {pct:5.1f} %  Wilson 95% CI [{lo:.1f}, {hi:.1f}] %"


def b(x: str) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes")


def read_bust(csv_path: Path) -> dict:
    """{system: row} from the `bust` CSV. The system comes from the molecule
    name (`<PDB>_poseN`) or from the directory of the file."""
    out = {}
    if not csv_path.exists():
        return out
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        name = (r.get("molecule") or "").split("_")[0]
        if not name:
            name = Path(r["file"]).parent.parent.name
        out[name] = r
    return out


def analyse(var: Path, out_file, exclude: frozenset = frozenset()) -> None:
    def pr(*a):
        print(*a)
        print(*a, file=out_file)

    strata = {}
    plan = var / "plan_estratos.csv"
    if plan.exists():
        strata = {r["pdb"]: r["estrato"]
                  for r in csv.DictReader(open(plan, encoding="utf-8"))}

    for kind in ("top1", "best"):
        rows = read_bust(var / f"pb_{kind}.csv")
        if not rows:
            pr(f"\n[{var.name}/{kind}] no pb_{kind}.csv")
            continue
        counted = [s for s in rows if s not in exclude]
        groups = {"ALL": sorted(counted)}
        if strata:
            for e in sorted(set(strata.get(s, "?") for s in counted)):
                groups[f"stratum {e}"] = sorted(
                    s for s in counted if strata.get(s, "?") == e)
        pr(f"\n===== {var} | pose {kind} "
           f"({'no. 1 by Vina score' if kind == 'top1' else 'the lowest RMSD of the 20'})")
        left_out = sorted(s for s in rows if s in exclude)
        if left_out:
            pr(f"  excluded from the rates ({len(left_out)}): "
               f"{', '.join(left_out)}")
        for name, systems in groups.items():
            n = len(systems)
            if not n:
                continue
            rmsd_ok = [s for s in systems if b(rows[s][RMSD_COL])]
            pbv = [s for s in systems
                   if all(b(rows[s].get(c, "True")) for c in CHECKS)]
            both = [s for s in systems if s in rmsd_ok and s in pbv]
            pr(f"  --- {name} (n = {n})")
            pr(f"      RMSD <= 2 A             : {rate(len(rmsd_ok), n)}")
            pr(f"      PB-valid                : {rate(len(pbv), n)}")
            pr(f"      RMSD <= 2 A and PB-valid: {rate(len(both), n)}")
            vals = sorted(float(rows[s]["rmsd"]) for s in systems
                          if rows[s].get("rmsd"))
            if vals:
                pr(f"      RMSD (A): min {vals[0]:.2f}  median "
                   f"{vals[len(vals) // 2]:.2f}  max {vals[-1]:.2f}")
        # which checks fail
        failures = {}
        for s, r in rows.items():
            for c in CHECKS:
                if not b(r.get(c, "True")):
                    failures.setdefault(c, []).append(s)
        pr("  PoseBusters checks that fail:")
        if not failures:
            pr("      none: every pose is PB-valid")
        for c, ss in sorted(failures.items(), key=lambda kv: -len(kv[1])):
            pr(f"      {c}: {len(ss)}  ({', '.join(sorted(ss))})")
        # per-system table
        pr(f"  {'PDB':6} {'RMSD_pb':>8} {'RMSD_mdprep':>11} {'<=2A':>5} "
           f"{'PB-valid':>9}  stratum")
        for s in sorted(rows):
            r = rows[s]
            rj = var / s / "redock.json"
            rm = ""
            if rj.exists():
                d = json.loads(rj.read_text(encoding="utf-8"))
                rm = f"{d['rmsd_pose1' if kind == 'top1' else 'mejor_rmsd']:.3f}"
            pbv = all(b(r.get(c, "True")) for c in CHECKS)
            pr(f"  {s:6} {float(r['rmsd']):8.3f} {rm:>11} "
               f"{str(b(r[RMSD_COL])):>5} {str(pbv):>9}  "
               f"{strata.get(s, '-')}"
               f"{'  EXCLUDED' if s in exclude else ''}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="PoseBusters rates")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--exclude", "--excluir", dest="exclude", default="",
                    help="comma-separated PDBs that do not count in the rates")
    ap.add_argument("--output", "--salida", dest="output", default=None,
                    help="summary file (default RESUMEN.txt)")
    a = ap.parse_args()
    exclude = frozenset(x.strip().upper() for x in a.exclude.split(",")
                        if x.strip())
    if a.output:
        dest = Path(a.output)
    else:
        dest = Path(a.variants[0]).parent / "RESUMEN.txt" \
            if len(a.variants) == 1 else Path.cwd() / "RESUMEN.txt"
    with open(dest, "w", encoding="utf-8") as f:
        print(__doc__, file=f)
        print(__doc__)
        for v in a.variants:
            analyse(Path(v).resolve(), f, exclude)
    print(f"\n-> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
