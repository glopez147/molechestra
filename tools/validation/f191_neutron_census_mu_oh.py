"""F191: PDB census looking for the H of a mu-hydroxide that bridges two metals.

Reproduces the measurement cited in `molechestra/water.py::_bridge_frame` and in the
F191 entry of ANALISIS.md. It answers a single question:

    is there any structure in the PDB where the H (or D) of a solvent O
    that bridges two metal centres is SEEN?

That is the geometry molechestra builds with `--metal-water oh` at a dinuclear
site, and the only experiment that could measure it head-on is **neutron**
diffraction (X-rays do not see that H except at sub-angstrom resolution).

How it works
------------
1. Asks the RCSB search API for **all** the entries with
   `exptl.method = NEUTRON DIFFRACTION`, and then for those that also have a
   transition metal or Mg as a heteroatom.
2. Downloads the mmCIF of each one and looks for every O that has **two or more**
   metal atoms closer than `--cutoff` A (2.60 by default, the same order as the
   first-shell cutoffs of `molechestra/metalsites.py`).
3. For each candidate it prints the metal-metal distance, the M-O-M angle, the
   H/D hanging from that O and, if any, the M-O-H angle of each one, the
   angle of the O-H bond **out of the M-O-M plane** and the sum of the three
   angles at the O (360 degrees = trigonal planar; less = pyramidal).

Two filters discard the false positives, and the script flags them instead of
hiding them:

  `SAME SITE (altloc)`     the two metals are less than 1 A apart: it is not a
                           dinuclear site, it is the SAME metal modelled in two
                           positions (or two elements) with partial occupancy.
  `MINOR OCCUPANCY`        one of the two has occupancy < 0.5: it is a minority
                           alternate position, not a second centre.

Result as of 2026-11-19 (262 neutron entries; the metal filter is done by
the parser, not by the query, so metals inside HEM, MN3 or SF4 are
also included):

  * **No SOLVENT O** bridges two real metal centres with its H/D
    modelled. That is: the H geometry of a dinuclear mu-hydroxide **is not
    observed** in any protein of the PDB (the CSD/ICSD were not consulted).
  * There ARE **7 ALCOHOL oxygens** bridging two metals with their D
    seen, and all 7 are pyramidal, with the O-D bond between **54 and 72 degrees
    out of the M-O-M plane** (sum of the three angles at the O: 270 to 319
    degrees, never 360): the fucose O3 between the two Ca of the lectin LecB
    (7PRG, 4 copies, Nat Commun 2022, 13, 194,
    doi 10.1038/s41467-021-27871-8) and the sugar O2 between M1 and M2 of
    xylose isomerase (3KCO/4DVO/4QDW, Structure 2010, 18, 688,
    doi 10.1016/j.str.2010.03.011). **They are not hydroxides**: their O has four
    substituents (C, M1, M2, H) and it is the carbon that sets which side of the
    plane the H falls on. In a mu-OH that place is taken by a lone pair, which the
    structure does not see.

What DOES show up for the case of a SINGLE metal, and went into the docstring of
`water.hydrogens`, is the **terminal** hydroxide of 6L46 (copper nitrite
reductase, neutrons at 1.50 A; Fukuda et al., PNAS 2020, 117(8), 4071-4077,
doi 10.1073/pnas.1918125117): `--terminal` prints it together with the
coordinated waters of the same structure.

The output of that run is frozen in `f191_censo_20261119.txt`, next to this file
(the wording is this script's current one; the numbers are the ones it printed):
the PDB grows, so re-running the script will give other numbers.

Usage (needs network; `curl` if urllib does not have the certificates):

  python3 tools/validation/f191_neutron_census_mu_oh.py --out /tmp/f191
  python3 tools/validation/f191_neutron_census_mu_oh.py --terminal 6L46

Exits with 1 if any download fails.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.parse

#: Elements the census counts as "metal" (the same ones the first-shell cutoffs
#: of `molechestra/metalsites.py` look at, plus Ca and Mg).
METALS = ("ZN", "NI", "MN", "FE", "CU", "MG", "CD", "CO", "CA")

#: Two metals closer than this are not a dinuclear site: they are altlocs of the same one.
D_SAME_SITE = 1.0

#: A metal below this occupancy is a minority alternate position.
MIN_OCC = 0.5

#: Minimum M-O-M angle for an O to be able to bridge TWO real centres. It is not
#: a new threshold: with M-O-M < 90 degrees the two metals end up closer to
#: each other than sqrt(2)*d(O-M), that is almost touching, and what is there is the
#: same metal modelled in two positions. It is the same 90 that the
#: cation-proton guard of `s04_recprep` uses.
MIN_ANGLE = 90.0

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DOWNLOAD_URL = "https://files.rcsb.org/download/%s.cif"


def _curl(url: str, dest: str | None = None) -> str:
    """GET with curl (urllib fails on Windows without the certificate bundle)."""
    cmd = ["curl", "-sSfL", url]
    if dest:
        cmd += ["-o", dest]
    p = subprocess.run(cmd, capture_output=True, text=not dest)
    if p.returncode != 0:
        raise RuntimeError("curl failed (%s): %s" % (url, p.stderr))
    return "" if dest else p.stdout


def neutron_entries(with_metal: bool) -> list[str]:
    nodes = [{"type": "terminal", "service": "text",
              "parameters": {"attribute": "exptl.method",
                             "operator": "exact_match",
                             "value": "NEUTRON DIFFRACTION"}}]
    if with_metal:
        nodes.append({
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": "rcsb_nonpolymer_entity_container_identifiers"
                             ".nonpolymer_comp_id",
                "operator": "in", "value": list(METALS) + ["FE2"]}})
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes},
         "return_type": "entry",
         "request_options": {"paginate": {"start": 0, "rows": 500},
                             "results_content_type": ["experimental"]}}
    d = json.loads(_curl(SEARCH_URL + "?json=" + urllib.parse.quote(json.dumps(q))))
    return [r["identifier"] for r in d.get("result_set", [])]


def atoms(path: str) -> list[dict]:
    out = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            f = line.split()
            if len(f) < 21:
                continue
            try:
                xyz = (float(f[10]), float(f[11]), float(f[12]))
                occ = float(f[13])
            except ValueError:
                continue
            out.append({"elem": f[2], "name": f[3], "alt": f[4], "res": f[5],
                        "xyz": xyz, "occ": occ, "num": f[16], "ch": f[18]})
    return out


def _dist(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _ang(a, o, b) -> float:
    u = [x - y for x, y in zip(a, o)]
    w = [x - y for x, y in zip(b, o)]
    c = sum(x * y for x, y in zip(u, w)) / (_dist(a, o) * _dist(b, o))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def out_of_plane(o, m1, m2, h) -> float:
    """Angle between the O-H bond and the M-O-M plane, in degrees (0 = in the plane)."""
    u = [x - y for x, y in zip(m1, o)]
    w = [x - y for x, y in zip(m2, o)]
    n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2],
         u[0] * w[1] - u[1] * w[0]]
    ln = math.sqrt(sum(c * c for c in n))
    oh = [x - y for x, y in zip(h, o)]
    loh = math.sqrt(sum(c * c for c in oh))
    if ln == 0.0 or loh == 0.0:
        return float("nan")
    s = abs(sum(a * b for a, b in zip(n, oh))) / (ln * loh)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def census(pid: str, path: str, cutoff: float, with_h: list) -> tuple[int, int]:
    ats = atoms(path)
    mets = [a for a in ats if a["elem"] in METALS]
    oxys = [a for a in ats if a["elem"] == "O"]
    hs = [a for a in ats if a["elem"] in ("H", "D")]
    real = discarded = 0
    for o in oxys:
        near = [m for m in mets if _dist(o["xyz"], m["xyz"]) < cutoff]
        for i in range(len(near)):
            for j in range(i + 1, len(near)):
                m1, m2 = near[i], near[j]
                dmm = _dist(m1["xyz"], m2["xyz"])
                own = [h for h in hs if _dist(o["xyz"], h["xyz"]) < 1.25]
                amom = _ang(m1["xyz"], o["xyz"], m2["xyz"])
                if dmm < D_SAME_SITE:
                    flag = "  <- SAME SITE (two positions of the same metal)"
                elif amom < MIN_ANGLE:
                    flag = "  <- M-O-M < 90: alternate positions, not a bridge"
                elif min(m1["occ"], m2["occ"]) < MIN_OCC:
                    flag = "  <- MINOR OCCUPANCY"
                else:
                    flag = ""
                print("%s  O %s%s/%s occ %.2f | %s occ %.2f d=%.2f | %s occ %.2f "
                      "d=%.2f | d(M-M)=%.2f M-O-M=%.1f | H/D=%d%s"
                      % (pid, o["res"], o["num"], o["name"], o["occ"],
                         m1["res"], m1["occ"], _dist(o["xyz"], m1["xyz"]),
                         m2["res"], m2["occ"], _dist(o["xyz"], m2["xyz"]),
                         dmm, _ang(m1["xyz"], o["xyz"], m2["xyz"]),
                         len(own), flag))
                if flag:
                    discarded += 1
                    continue
                real += 1
                if own:
                    with_h.append("%s %s%s/%s" % (pid, o["res"], o["num"],
                                                  o["name"]))
                for h in own:
                    a1 = _ang(m1["xyz"], o["xyz"], h["xyz"])
                    a2 = _ang(m2["xyz"], o["xyz"], h["xyz"])
                    print("      %s: M1-O-H=%.1f M2-O-H=%.1f out_of_plane=%.1f"
                          " angle_sum=%.1f"
                          % (h["name"], a1, a2,
                             out_of_plane(o["xyz"], m1["xyz"], m2["xyz"],
                                          h["xyz"]),
                             _ang(m1["xyz"], o["xyz"], m2["xyz"]) + a1 + a2))
    return real, discarded


def terminal(pid: str, path: str, cutoff: float) -> None:
    """The M-O-H of TERMINAL waters and hydroxides (a single metal)."""
    ats = atoms(path)
    mets = [a for a in ats if a["elem"] in METALS and a["occ"] >= MIN_OCC]
    hs = [a for a in ats if a["elem"] in ("H", "D")]
    for o in [a for a in ats if a["elem"] == "O"]:
        near = [m for m in mets if _dist(o["xyz"], m["xyz"]) < cutoff]
        own = [h for h in hs if _dist(o["xyz"], h["xyz"]) < 1.25]
        if len(near) != 1 or not own:
            continue
        m = near[0]
        print("%s  O %s%s occ %.2f  d(O-M)=%.3f  %s  %s"
              % (pid, o["res"], o["num"], o["occ"], _dist(o["xyz"], m["xyz"]),
                 "HYDROXIDE (1 H/D)" if len(own) == 1 else "water (2 H/D)",
                 "  ".join("%s: M-O-H=%.1f r(O-H)=%.2f"
                           % (h["name"], _ang(m["xyz"], o["xyz"], h["xyz"]),
                              _dist(o["xyz"], h["xyz"])) for h in own)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="f191_censo",
                    help="folder where the mmCIF files are cached")
    ap.add_argument("--cutoff", "--corte", dest="cutoff", type=float, default=2.60,
                    help="O-metal distance that counts as coordination (A)")
    ap.add_argument("--terminal", nargs="*", metavar="PDBID",
                    help="instead of the census, print the terminal M-O-H "
                         "of these entries")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    ids = a.terminal if a.terminal else neutron_entries(with_metal=False)
    if not a.terminal:
        print("neutron entries in the PDB: %d" % len(ids))
    real = discarded = 0
    with_h: list[str] = []
    for pid in ids:
        path = os.path.join(a.out, pid + ".cif")
        if not os.path.exists(path):
            try:
                _curl(DOWNLOAD_URL % pid, path)
            except RuntimeError as e:
                print("ERROR downloading %s: %s" % (pid, e), file=sys.stderr)
                return 1
        if a.terminal:
            terminal(pid, path, a.cutoff)
        else:
            r, d = census(pid, path, a.cutoff, with_h)
            real += r
            discarded += d
    if not a.terminal:
        print("\ndiscarded candidates (same site / M-O-M < 90 / occupancy "
              "< %.2f): %d" % (MIN_OCC, discarded))
        print("M-O-M bridges between TWO real metal centres: %d" % real)
        print("of those, with H/D modelled on the bridging O: %d%s"
              % (len(with_h), (" -> " + ", ".join(with_h)) if with_h else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
