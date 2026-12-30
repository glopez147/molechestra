"""f341_compare.py - F341: RESP charges of the large model with the ESP in a
continuum dielectric against the gas-phase ones that went into the package.

    python3 f341_compare.py RUN_DIR OUT_DIR [VARIANT ...]

Reads RUN_DIR/SITE_large.pdb (atom order of the RESP fit), RUN_DIR/resp2.chg
(the gas-phase charges MCPB used) and RUN_DIR/resp2.in (the atoms whose charge
is fixed, ivary = -1 or a value forced by the constraint block), and
OUT_DIR/VARIANT/resp/resp2.chg. Only the atoms that go into the package are
compared: the three Cys (residues other than ACE/NME) and the cluster (FE,
SUL). Fixed backbone atoms are excluded from the RMS (their difference is zero
by construction); group sums are per Cys residue and for the cluster.
Criterion of the project (PROJECT.md 12.24): RMS <= 0.10 e and
|delta(group sum)| <= 0.10 e.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def read_chg(path: Path) -> np.ndarray:
    return np.array([float(x) for x in path.read_text().split()])


def fixed_atoms(resp_in: Path, natom: int) -> set[int]:
    """1-based atoms fixed by a single-atom constraint ('1  value' + '1  i')."""
    lines = resp_in.read_text().splitlines()
    fixed = set()
    for i, ln in enumerate(lines[:-1]):
        a, b = ln.split(), lines[i + 1].split()
        if len(a) == 2 and len(b) == 2 and a[0] == "1" and b[0] == "1":
            try:
                float(a[1])
                k = int(b[1])
            except ValueError:
                continue
            if "." in a[1] and 1 <= k <= natom:
                fixed.add(k)
    return fixed


def main(run_dir: str, out_dir: str, variants: list[str]) -> int:
    run, out = Path(run_dir), Path(out_dir)
    atoms = [ln for ln in (run / "SITE_large.pdb").read_text().splitlines()
             if ln.startswith(("ATOM", "HETATM"))]
    names = [a[12:16].strip() for a in atoms]
    resn = [a[17:20].strip() for a in atoms]
    resi = [int(a[22:26]) for a in atoms]
    q0 = read_chg(run / "resp2.chg")
    n = len(atoms)
    if len(q0) != n:
        raise SystemExit(f"{len(q0)} charges for {n} atoms")
    fixed = fixed_atoms(run / "resp2.in", n)
    pkg = [i for i in range(n) if resn[i] not in ("ACE", "NME")]
    free = [i for i in pkg if (i + 1) not in fixed]
    groups: dict[str, list[int]] = {}
    for i in pkg:
        key = "cluster" if resn[i] in ("FE", "SUL") else f"{resn[i]}{resi[i]}"
        groups.setdefault(key, []).append(i)
    # united atoms (as in PROJECT.md 12.23/12.24): every heavy atom carries the
    # H nearest to it; compared where at least one member is free
    xyz = np.array([[float(a[30:38]), float(a[38:46]), float(a[46:54])]
                    for a in atoms])
    elem = ["H" if nm.startswith("H") else nm for nm in names]
    heavy = [i for i in pkg if elem[i] != "H"]
    united = {i: [i] for i in heavy}
    for i in pkg:
        if elem[i] == "H":
            j = min(heavy, key=lambda k: float(((xyz[k] - xyz[i]) ** 2).sum()))
            united[j].append(i)
    united = {i: m for i, m in united.items()
              if any((k + 1) not in fixed for k in m)}
    # the united atoms whose heavy atom is fixed (N, CA) only carry the delta
    # of their H: the review of F341 asked for the RMS without them too
    united_free_heavy = [i for i in united if (i + 1) not in fixed]
    # first sphere as in PROJECT.md 12.24 (metal + the atom bound to it): each
    # Fe with the terminal Cys SG nearest to it
    sg = [i for i in pkg if names[i] == "SG"]
    fe_sg = {}
    for i in pkg:
        if resn[i] == "FE" and sg:
            j = min(sg, key=lambda k: float(((xyz[k] - xyz[i]) ** 2).sum()))
            fe_sg[f"{names[i]}{resi[i]}+SG{resi[j]}"] = (united.get(i, [i])
                                                        + united.get(j, [j]))
    report = {"n_package_atoms": len(pkg), "n_free": len(free),
              "n_united_compared": len(united),
              "n_united_free_heavy": len(united_free_heavy),
              "fixed_in_package": [f"{names[i]}{resi[i]}" for i in pkg
                                   if (i + 1) in fixed]}
    for v in variants:
        q = read_chg(out / v / "resp" / "resp2.chg")
        d = q - q0
        r = {"rms_free": float(np.sqrt((d[free] ** 2).mean())),
             "max_abs_free": float(np.abs(d[free]).max()),
             "atom_max": f"{names[free[int(np.abs(d[free]).argmax())]]}"
                         f"{resi[free[int(np.abs(d[free]).argmax())]]}",
             "total": float(q.sum()),
             "groups": {k: {"gas": round(float(q0[ix].sum()), 4),
                            v: round(float(q[ix].sum()), 4),
                            "delta": round(float(d[ix].sum()), 4)}
                        for k, ix in groups.items()},
             "fe": {f"{names[i]}{resi[i]}": [round(float(q0[i]), 4),
                                             round(float(q[i]), 4)]
                    for i in pkg if resn[i] == "FE"},
             "per_atom": {f"{names[i]}{resi[i]}":
                          [round(float(q0[i]), 4), round(float(q[i]), 4)]
                          for i in free}}
        du = np.array([d[m].sum() for m in united.values()])
        r["rms_united"] = float(np.sqrt((du ** 2).mean()))
        r["max_abs_united"] = float(np.abs(du).max())
        r["per_united"] = {f"{names[i]}{resi[i]}": round(float(d[m].sum()), 4)
                           for i, m in united.items()}
        dh = np.array([d[united[i]].sum() for i in united_free_heavy])
        r["rms_united_free_heavy"] = float(np.sqrt((dh ** 2).mean()))
        r["fe_plus_sg_delta"] = {k: round(float(d[m].sum()), 4)
                                 for k, m in fe_sg.items()}
        r["max_abs_group_delta"] = max(abs(g["delta"])
                                       for g in r["groups"].values())
        report[v] = r
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
