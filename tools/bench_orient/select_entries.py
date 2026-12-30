"""Selection of the OPM entries for the orientation benchmark (F745).

Criterion (declared, reproducible):
* OPM primary structures (API `primary_structures`, one row per protein
  representation OPM keeps as primary), type Transmembrane only: the F650
  tilt alarm (5 deg, Lomize et al. NAR 2012) is defined for TM proteins.
* Four strata, so that every OPM class of TM protein is represented and
  monomers and oligomers of the dominant class are both present:
    A1  Alpha-helical polytopic, one subunit             10
    A2  Alpha-helical polytopic, more than one subunit   10
    BT  Bitopic proteins                                   8
    BB  Beta-barrel transmembrane                          8
  The allocation is NOT proportional to OPM (84 % of TM primaries are
  alpha-polytopic): per-stratum results are reported as well as the pooled
  ones, and the pooled numbers are not an estimate for "OPM as a whole".
* Within a stratum: pdbids sorted, shuffled with random.Random(42), taken in
  that order. An entry is skipped (and the next one taken) only if OPM's
  file cannot be downloaded or has no ATOM records, or if it has more than
  MAX_RESIDUES residues: that cap is a COMPUTE budget, not a scientific
  criterion (pymemembed runs a 5x genetic algorithm on one core per entry;
  the pending item budgets 1-2 h of CPU). Skips are written out.

Usage: python select_entries.py API_JSON OUT_TSV DOWNLOAD_DIR
API_JSON: a saved copy of
  https://opm-back.cc.lehigh.edu/opm-backend/primary_structures?pageSize=20000
(its SHA-256 and object count go into the TSV header).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

from molechestra import membrane_orient as mo
from molechestra import pdbio

SEED = 42
#: compute budget (see the docstring); measured cost per entry is in F745
MAX_RESIDUES = 3000
STRATA = (
    ("A1", 10, lambda o: o["classtype_id"] == 1
     and (o.get("structure_subunits_count") or 0) == 1),
    ("A2", 10, lambda o: o["classtype_id"] == 1
     and (o.get("structure_subunits_count") or 0) > 1),
    ("BT", 8, lambda o: o["classtype_id"] == 11),
    ("BB", 8, lambda o: o["classtype_id"] == 2),
)
TRANSMEMBRANE = 1   # OPM `types`: 1 Transmembrane


def residues(pdb: Path) -> int:
    return len({(a.chain, a.resseq, a.icode) for a in pdbio.iter_atoms(pdb)
                if a.record == "ATOM" and a.resname != "DUM"})


def main(argv=None) -> int:
    api, out, dl = (Path(p) for p in (argv or sys.argv[1:]))
    raw = api.read_bytes()
    objs = json.loads(raw)["objects"]
    tm = [o for o in objs if o["type_id"] == TRANSMEMBRANE]
    dl.mkdir(parents=True, exist_ok=True)
    rows, skips = [], []
    for name, quota, pred in STRATA:
        pool = sorted((o for o in tm if pred(o)), key=lambda o: o["pdbid"])
        order = [o["pdbid"] for o in pool]
        random.Random(SEED).shuffle(order)
        by_id = {o["pdbid"]: o for o in pool}
        taken = 0
        for pid in order:
            if taken == quota:
                break
            o = by_id[pid]
            try:
                f = mo.fetch_opm(pid, dl)
            except Exception as e:               # noqa: BLE001 - recorded
                skips.append((name, pid, f"download: {type(e).__name__}"))
                continue
            if f is None:
                skips.append((name, pid, "no OPM file"))
                continue
            n = residues(f)
            if n == 0:
                skips.append((name, pid, "no ATOM records"))
                continue
            if n > MAX_RESIDUES:
                skips.append((name, pid, f"{n} residues > {MAX_RESIDUES}"))
                continue
            rows.append((name, pid, n, o.get("structure_subunits_count"),
                         o.get("subunit_segments"), o.get("thickness"),
                         o.get("tilt"), o.get("tilterror"),
                         o.get("resolution"), o.get("membrane_name_cache"),
                         (o.get("name") or "").replace("\t", " ")))
            taken += 1
        print(f"{name}: {taken}/{quota} from a pool of {len(pool)}")
    with open(out, "w", encoding="utf-8", newline="\n") as g:
        g.write(f"# OPM API snapshot sha256={hashlib.sha256(raw).hexdigest()} "
                f"objects={len(objs)} transmembrane={len(tm)} seed={SEED} "
                f"max_residues={MAX_RESIDUES}\n")
        g.write("stratum\tpdbid\tresidues\tsubunits\ttm_segments\t"
                "opm_thickness\topm_tilt\topm_tilterror\tresolution\t"
                "membrane\tname\n")
        for r in rows:
            g.write("\t".join("" if v is None else str(v) for v in r) + "\n")
        for s in skips:
            g.write(f"# skipped\t{s[0]}\t{s[1]}\t{s[2]}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
