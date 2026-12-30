"""Compares two variants of an molechestra redocking over the COMMON set and in a
PAIRED way.

Why comparing two RESUMEN.txt head to head does not work: each variant leaves
analysable the systems that went well for it, and those sets **need not be the
same** (in the 2026-11-20 campaign, CPU left 76 and GPU 80, with 7 systems that
only worked on GPU and 3 only on CPU, because the runs were from different
dates and the code had changed). That difference in n **is not what is meant to
be measured**.

Here only the PDBs present in both variants are taken and, since it is the SAME
ligand with two treatments, the correct comparison is **paired**: exact McNemar
over the discordant pairs, not two separate proportions.

Usage:
    compare_cpu_gpu.py DIR_A DIR_B [--exclude 1GPK,1OF6] [--threshold 2.0]

DIR_A and DIR_B are the `sys/` of each variant (the ones with
`<PDB>/redock.json`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

#: F144: their SMILES is the enantiomer of the crystal, they do not measure the
#: protocol
EXCLUDED_DEFAULT = "1GPK,1OF6"


def _read(root: Path) -> dict[str, dict]:
    """{PDB: {'top1': rmsd of pose 1 by score, 'mejor': minimum rmsd}}."""
    out = {}
    for j in sorted(root.glob("*/redock.json")):
        d = json.loads(j.read_text())
        if d.get("rmsd_pose1") is None:
            continue
        out[j.parent.name] = {"top1": float(d["rmsd_pose1"]),
                              "mejor": (float(d["mejor_rmsd"])
                                        if d.get("mejor_rmsd") is not None
                                        else None)}
    return out


def wilson(k: int, n: int) -> tuple[float, float, float]:
    """Proportion and its Wilson (score) 95 % CI, the one fit for small n."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p, z = k / n, 1.959963985
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h))


def exact_mcnemar(b: int, c: int) -> float:
    """Two-tailed p of the exact test (binomial 1/2) over the discordants."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _block(name: str, a: dict, b: dict, common: list[str], key: str,
           tag_a: str, tag_b: str, threshold: float) -> None:
    missing = [p for p in common if a[p][key] is None or b[p][key] is None]
    usable = [p for p in common if p not in missing]
    print(f"\n{name} (n = {len(usable)}"
          + (f", {len(missing)} without data" if missing else "") + "):")
    for tag, m in ((tag_a, a), (tag_b, b)):
        k = sum(m[p][key] <= threshold for p in usable)
        t, lo, hi = wilson(k, len(usable))
        print(f"  {tag:22s} {k}/{len(usable)} = {t:5.1f} %  "
              f"Wilson 95% CI [{lo:.1f}, {hi:.1f}] %")
    only_a = [p for p in usable if a[p][key] <= threshold < b[p][key]]
    only_b = [p for p in usable if b[p][key] <= threshold < a[p][key]]
    print(f"  concordant {len(usable) - len(only_a) - len(only_b)}, "
          f"discordant {len(only_a) + len(only_b)}")
    print(f"    only {tag_a} succeeds ({len(only_a)}): {only_a}")
    print(f"    only {tag_b} succeeds ({len(only_b)}): {only_b}")
    print(f"    exact McNemar, p = {exact_mcnemar(len(only_a), len(only_b)):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--exclude", "--excluir", dest="exclude",
                    default=EXCLUDED_DEFAULT,
                    help=f"PDBs that do not count (default: {EXCLUDED_DEFAULT})")
    ap.add_argument("--threshold", "--umbral", dest="threshold", type=float,
                    default=2.0,
                    help="RMSD (A) that counts as a success (default: 2.0)")
    args = ap.parse_args()

    ra, rb = Path(args.dir_a).expanduser(), Path(args.dir_b).expanduser()
    tag_a, tag_b = ra.parent.name or ra.name, rb.parent.name or rb.name
    excl = {x.strip().upper() for x in args.exclude.split(",") if x.strip()}
    a, b = _read(ra), _read(rb)
    common = sorted((set(a) & set(b)) - excl)

    print(f"A = {ra}   ({tag_a})\nB = {rb}   ({tag_b})")
    print(f"excluded: {sorted(excl)}")
    print(f"A n={len(a)}  B n={len(b)}  COMMON n={len(common)}")
    print(f"  only in A: {sorted(set(a) - set(b))}")
    print(f"  only in B: {sorted(set(b) - set(a))}")

    _block("TOP-1 (pose 1 by score: what the pipeline would use)",
           a, b, common, "top1", tag_a, tag_b, args.threshold)
    _block("BEST of the poses (measures the SEARCH, not the ranking)",
           a, b, common, "mejor", tag_a, tag_b, args.threshold)

    dif = sorted(((abs(a[p]["top1"] - b[p]["top1"]), p) for p in common),
                 reverse=True)
    if dif:
        meds = sorted(d for d, _ in dif)
        print(f"\n|RMSD(A) - RMSD(B)| in top-1: median "
              f"{meds[len(meds) // 2]:.2f} A")
        print("  the 5 most different: "
              + ", ".join(f"{p} ({d:.2f})" for d, p in dif[:5]))


if __name__ == "__main__":
    main()
