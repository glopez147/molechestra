"""Heme c of molechestra (MCPB.py + Psi4) against the BioDC files of the same species.

Compares, by ATOM NAME, the Fe-ligand bonds (r0, k) of the two frcmod and the
charges of the Fe, the four porphyrin N, NE2 of the His and SD of the Met.
BioDC (github.com/Mag14011/BioDC, V2.2/ForceFieldLib, MIT licence) is a
comparison, not a reference: its derivation is not documented (see
molechestra/cofactors/published/metal/README.md).

usage:
  python compare_hemo_c_biodc.py <molechestra mcpb dir> <BioDC .frcmod> <BioDC .lib>
e.g. for ferricytochrome c (His/Met, Fe(III)):
  ... w_1HRC/mcpb Oxidized_HisMetLigated_c-heme.frcmod \
      Oxidized_HisMetLigated_c-heme_RESP.lib
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

NAMES = ("FE", "NA", "NB", "NC", "ND", "NE2", "SD")


def mol2_atoms(path: Path) -> dict[str, tuple[str, float]]:
    out, inside = {}, False
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            inside = line.strip() == "@<TRIPOS>ATOM"
            continue
        p = line.split()
        if inside and len(p) >= 9:
            out[p[1]] = (p[5], float(p[8]))
    return out


def lib_atoms(path: Path) -> dict[str, tuple[str, float]]:
    out, inside = {}, False
    for line in path.read_text().splitlines():
        if re.match(r"!entry\.\w+\.unit\.atoms table", line):
            inside = True
            continue
        if line.startswith("!"):
            inside = False
            continue
        if inside:
            p = line.split()
            out[p[0].strip('"')] = (p[1].strip('"'), float(p[-1]))
    return out


def metal_bonds(frcmod: Path, metal: str) -> dict[str, tuple[float, float]]:
    out, sec = {}, None
    for line in frcmod.read_text().splitlines():
        s = line.strip()
        if s in ("BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "NONB", "MASS"):
            sec = s
            continue
        if sec == "BOND" and "-" in line[:5]:
            a, b = (x.strip() for x in line[:5].split("-"))
            if metal in (a, b):
                k, r0 = (float(x) for x in line[5:].split()[:2])
                out[b if a == metal else a] = (k, r0)
    return out


def table(atoms: dict, frcmod: Path) -> dict[str, dict]:
    metal = atoms["FE"][0]
    bonds = metal_bonds(frcmod, metal)
    out = {}
    for n in NAMES:
        if n not in atoms:
            continue
        t, q = atoms[n]
        out[n] = {"type": t, "q": q, "bond": bonds.get(t) if n != "FE"
                  else None}
    return out


def main(mcpb_dir: str, biodc_frcmod: str, biodc_lib: str) -> None:
    d = Path(mcpb_dir)
    ours = {}
    for f in d.glob("*.mol2"):
        if f.name in ("FE.mol2", "HEC.mol2", "WAT.mol2"):
            continue
        ours.update(mol2_atoms(f))
    a = table(ours, d / "SITE_mcpbpy.frcmod")
    b = table(lib_atoms(Path(biodc_lib)), Path(biodc_frcmod))
    print(f"{'atom':5} {'q molechestra':>9} {'q BioDC':>8} | {'r0 molechestra':>9} "
          f"{'r0 BioDC':>8} {'k molechestra':>8} {'k BioDC':>7}")
    for n in NAMES:
        if n not in a or n not in b:
            continue
        x, y = a[n], b[n]
        line = f"{n:5} {x['q']:9.4f} {y['q']:8.4f} |"
        if x["bond"] and y["bond"]:
            line += (f" {x['bond'][1]:9.4f} {y['bond'][1]:8.4f} "
                     f"{x['bond'][0]:8.1f} {y['bond'][0]:7.1f}")
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:4])
