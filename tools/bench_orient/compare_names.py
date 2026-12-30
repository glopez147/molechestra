"""Summary of the F793 arms of the orientation benchmark (run_names.sh).

Usage: python compare_names.py ENTRIES_TSV OUT_TSV ARM_DIR [ARM_DIR ...]

The first ARM_DIR is the reference arm (A: OPM residue names). Per entry
(OUT_TSV): PPM3's angle to OPM (folded), |midplane shift|, thickness and its
difference from OPM's file REMARK, and PPM3's own result line, for each arm.
Summary (stdout), PRIMARY set (OPM's slab spanned, the F650/F745 criterion)
and all entries: n, median, IQR and the fraction within 5 deg / 1 A (the
bounds F745 cites, Lomize et al., NAR 2012, 40, D370), and every arm paired
against the reference: exact two-sided sign test on the angle to OPM, and how
many entries give the very same PPM3 result line.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import (BOUND_DEG, BOUND_THICK, describe,  # noqa: E402
                       sign_test)


def _row(r: dict) -> dict:
    p = r.get("ppm3") or {}
    v = p.get("vs_opm") or {}
    half = r.get("opm_half_thickness")
    th = p.get("ppm3_thickness")
    return {"angle": v.get("tilt_deg"),
            "dz": None if v.get("dz") is None else abs(v["dz"]),
            "thick": th,
            "dthick": (None if th is None or half is None
                       else round(abs(th - 2 * half), 2)),
            "line": p.get("ppm3_result"),
            "paired": v.get("paired_atoms"),
            "not_found": p.get("input_atoms_not_found"),
            "error": r.get("error") or p.get("error") or "",
            "span": r.get("opm_span_both_planes")}


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    entries_tsv, out = Path(argv[0]), Path(argv[1])
    arms = [Path(a) for a in argv[2:]]
    ids, strata, header = [], {}, None
    for line in entries_tsv.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if header is None:
            header = f
            continue
        m = dict(zip(header, f))
        ids.append(m["pdbid"])
        strata[m["pdbid"]] = m["stratum"]
    table = {}
    for arm in arms:
        for pid in ids:
            rj = arm / pid / "result.json"
            r = (json.loads(rj.read_text(encoding="utf-8")) if rj.is_file()
                 else {"error": "no result.json"})
            table[(arm.name, pid)] = _row(r)
    ref = arms[0].name
    cols = ["angle", "dz", "thick", "dthick", "paired", "not_found", "error",
            "line"]
    with open(out, "w", encoding="utf-8", newline="\n") as g:
        g.write("\t".join(["stratum", "pdbid", "span"]
                          + [f"{a.name}:{c}" for a in arms for c in cols])
                + "\n")
        for pid in ids:
            row = [strata[pid], pid, str(table[(ref, pid)]["span"])]
            for a in arms:
                d = table[(a.name, pid)]
                row += ["" if d[c] is None else str(d[c]) for c in cols]
            g.write("\t".join(row) + "\n")
    for label, keep in (("PRIMARY (OPM slab spanned)",
                         [p for p in ids if table[(ref, p)]["span"]]),
                        ("ALL entries", ids)):
        print(f"\n== {label}: {len(keep)} entries")
        for a in arms:
            ds = [table[(a.name, p)] for p in keep]
            print(f"  {a.name}: errors {sum(bool(d['error']) for d in ds)}")
            print("    angle vs OPM (deg):   ",
                  describe([d["angle"] for d in ds], BOUND_DEG))
            print("    |midplane shift| (A): ",
                  describe([d["dz"] for d in ds]))
            print("    |thickness - OPM| (A):",
                  describe([d["dthick"] for d in ds], BOUND_THICK))
            if a.name == ref:
                continue
            pr = [(table[(a.name, p)]["angle"], table[(ref, p)]["angle"])
                  for p in keep if table[(a.name, p)]["angle"] is not None
                  and table[(ref, p)]["angle"] is not None]
            w_a, w_r, pv = sign_test([x for x, _ in pr], [y for _, y in pr])
            same = sum(table[(a.name, p)]["line"] == table[(ref, p)]["line"]
                       and table[(a.name, p)]["line"] is not None
                       for p in keep)
            diff = [abs(x - y) for x, y in pr]
            print(f"    paired with {ref} (n={len(pr)}): closer to OPM "
                  f"{a.name} {w_a}, {ref} {w_r}, ties {len(pr) - w_a - w_r}; "
                  f"exact sign test p = {pv:.3g}; identical PPM3 result "
                  f"line {same}/{len(keep)}")
            print("    |angle - angle of ref| (deg):",
                  describe(diff, BOUND_DEG))
    return 0


if __name__ == "__main__":
    sys.exit(main())
