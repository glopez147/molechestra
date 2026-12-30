#!/usr/bin/env python3
"""Reproducible FreeSolv subset for P5 (hydration free energy).

Criterion (fixed BEFORE running anything; see README.md):
  1. eligible: SMILES with no formal charges; 3-25 heavy atoms; elements in
     {C,H,N,O,S,P,F,Cl,Br}. I is excluded because the 6-31G(d) basis of molechestra's
     RESP is not defined for iodine (Pople defines it up to Kr, without I).
     Experimental uncertainty <= 0.6 kcal/mol, which is the value FreeSolv
     assigns by default when the source does not give one (note in database.txt);
     larger values (1.93 in 50+ entries) are estimates with an error of the
     order of what we want to measure.
  2. base order: ids sorted alphabetically and shuffled with random.Random(42).
  3. greedy coverage of the functional groups of groups.txt (checkmol, shipped
     with FreeSolv): at each step take the molecule that covers the MOST groups not
     yet covered (tie: the first in the base order). Stops when there is no new
     group to cover or N_MAX - N_NO_GROUPS is reached.
  4. N_NO_GROUPS molecules without a functional group (alkanes/cycloalkanes), the
     first ones in the base order, as an apolar reference.
  5. Protocol validation: VALIDATION (fixed ids, small ones, they need not be
     in the subset).

Usage:  python3 select_molecules.py PATH/FreeSolv  > seleccion.tsv
Also writes to stderr the RMSE of the FreeSolv computed value (GAFF/AM1-BCC/TIP3P)
against experiment over the whole database and over the subset.

The column names and the "motivo" text of seleccion.tsv are kept in Spanish on purpose:
that file is already on disk and is read by the other P5 scripts, and re-running this
script has to reproduce it byte for byte.
"""
import math
import random
import sys
from pathlib import Path

from rdkit import Chem

N_MAX = 40
N_NO_GROUPS = 3
SEED = 42
EXPT_U_MAX = 0.6
ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br"}


def read_db(fs: Path):
    rows = {}
    for line in (fs / "database.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        c = [x.strip() for x in line.split(";")]
        rows[c[0]] = dict(id=c[0], smiles=c[1], name=c[2], expt=float(c[3]),
                          expt_u=float(c[4]), calc=float(c[5]),
                          calc_u=float(c[6]))
    return rows


def read_groups(fs: Path):
    g = {}
    for line in (fs / "groups.txt").read_text().splitlines()[1:]:
        c = [x.strip() for x in line.split(";")]
        g[c[0]] = sorted({x for x in c[2:] if x})
    return g


def eligible(smi: str) -> tuple[bool, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False, 0
    if any(a.GetFormalCharge() != 0 for a in m.GetAtoms()):
        return False, 0
    n = m.GetNumHeavyAtoms()
    els = {a.GetSymbol() for a in m.GetAtoms()}
    return (3 <= n <= 25 and els <= ELEMENTS), n


def rmse(pairs):
    return math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs))


def main():
    fs = Path(sys.argv[1])
    db, groups = read_db(fs), read_groups(fs)
    cand = []
    for cid in sorted(db):
        ok, n = eligible(db[cid]["smiles"])
        if ok and db[cid]["expt_u"] <= EXPT_U_MAX:
            db[cid]["n_heavy"] = n
            cand.append(cid)
    random.Random(SEED).shuffle(cand)

    chosen, reason, covered = [], {}, set()
    with_group = [c for c in cand if groups.get(c)]
    while len(chosen) < N_MAX - N_NO_GROUPS:
        best, gain = None, 0
        for c in with_group:
            if c in chosen:
                continue
            g = len(set(groups[c]) - covered)
            if g > gain:
                best, gain = c, g
        if best is None:
            break
        # Text written into seleccion.tsv: kept as it was (see the module docstring).
        reason[best] = "cubre: " + ", ".join(sorted(set(groups[best]) - covered))
        covered |= set(groups[best])
        chosen.append(best)
    no_group = [c for c in cand if not groups.get(c)][:N_NO_GROUPS]
    for c in no_group:
        reason[c] = "sin grupo funcional (referencia apolar)"
    chosen += no_group

    print("id\tsmiles\tnombre\tn_pesados\texpt\texpt_u\tcalc_fs\tcalc_fs_u\tgrupos\tmotivo")
    for c in chosen:
        d = db[c]
        print("\t".join(str(x) for x in (
            c, d["smiles"], d["name"], d["n_heavy"], d["expt"], d["expt_u"],
            d["calc"], d["calc_u"], "|".join(groups.get(c, [])), reason[c])))

    everything = [(d["calc"], d["expt"]) for d in db.values()]
    sub = [(db[c]["calc"], db[c]["expt"]) for c in chosen]
    print(f"# eligible={len(cand)} chosen={len(chosen)} "
          f"groups_covered={len(covered)}", file=sys.stderr)
    print(f"# RMSE calc(GAFF/AM1-BCC) vs expt, whole database n={len(everything)}: "
          f"{rmse(everything):.3f} kcal/mol", file=sys.stderr)
    print(f"# RMSE calc vs expt, subset n={len(sub)}: {rmse(sub):.3f} "
          "kcal/mol", file=sys.stderr)


if __name__ == "__main__":
    main()
