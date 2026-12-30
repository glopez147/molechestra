"""From the MCPB.py output of an Fe2S2/Fe3S4 site to the package molechestra loads
(cofactors/published/metal/fe2s2-ox-mcpb/ ...), F260.

What it changes is NAMES, not numbers (like tools/heme_metal/convert_4zf6.py):

  * the Fe and sulfide units of MCPB (one per atom) are merged into ONE unit
    for the cluster, with the atom names of the PDB chemical component (FES:
    FE1 FE2 S1 S2; F3S: FE1 FE3 FE4 S1-S4), so that the cluster is one residue
    of the complex like the SF4 of the Fe4S4 package; the Fe-S bonds that
    MCPB declares in its tleap input go into the BOND section of that mol2;
  * the units (CY1..., FE1...) and the types (M1..., Y1...) that MCPB names
    per run are renamed to names of this package only: MCPB gives the same
    names in every run, and the haem package and `--metal-sites mcpb` use
    them too (they would clash in tleap);
  * the charges, the types of the rest of the atoms and every term of the
    frcmod are copied as they are.

Usage (any python3):
    python3 make_package.py <MCPB run dir> <FES|F3S> <ox|red> <package dir>
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

#: per (cluster, state): cluster unit, prefix of the Cys units, first letter
#: of the types. The type names are two characters (frcmod columns): the
#: letter of the state + 1-3 (Fe, in CCD-name order), 4-7 (sulfides) and a-d
#: (SG of each Cys unit). No type of any parm/*.dat, frcmod.* or leaprc of
#: AmberTools 26 starts with J, K, V or W followed by a digit or a-d (grep of
#: dat/leap, 2026-11-23: Q and G ARE used, by leaprc.RNA.YIL, tumuc and
#: toyrna), and no lib/prep/leaprc has a residue FSO, FSR, F3O, F3R, CJ1-4,
#: CK1-4, CV1-3, CW1-3 (CR2 is a chromophore of xFPchromophores.lib).
NAMES = {("FES", "ox"): ("FSO", "CJ", "J"), ("FES", "red"): ("FSR", "CK", "K"),
         ("F3S", "ox"): ("F3O", "CV", "V"), ("F3S", "red"): ("F3R", "CW", "W")}
CITATION = ("Derived with MCPB.py (P. Li, K. M. Merz Jr., J. Chem. Inf. Model. "
            "56 (2016) 599, doi:10.1021/acs.jcim.5b00674) + Psi4 (molechestra "
            "mcpb), B3LYP/6-31G*, broken-symmetry determinant for the spin states of "
            "A. T. P. Carvalho, M. Swart, J. Chem. Inf. Model. 54 (2014) 613, "
            "doi:10.1021/ci400718m (Table 1; [Fe3S4]+ as M_S = 5/2, see the "
            "README of metal), on the cluster of a "
            "high-resolution ferredoxin (FES: PDB 1CZP; F3S: PDB 7FD1)")


def read_tleap_in(path: Path) -> dict:
    types, mol2, bonds, inside = [], [], [], False
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("addAtomTypes"):
            inside = True
            continue
        if inside:
            if s == "}":
                inside = False
                continue
            p = [x.strip('"') for x in s.strip("{} ").split()]
            if len(p) == 3:
                types.append(p)
            continue
        p = s.split()
        if len(p) == 4 and p[1] == "=" and p[2] == "loadmol2":
            mol2.append((p[0], p[3]))
        elif len(p) == 3 and p[0] == "bond":
            a, b = p[1].split("."), p[2].split(".")
            bonds.append((int(a[1]), a[2], int(b[1]), b[2]))
    return {"types": types, "mol2": mol2, "bonds": bonds}


def read_mol2(path: Path) -> dict:
    atoms, bonds, sec = [], [], None
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            sec = line.strip()[9:]
            continue
        p = line.split()
        if sec == "ATOM" and len(p) >= 9:
            atoms.append({"name": p[1], "x": float(p[2]), "y": float(p[3]),
                          "z": float(p[4]), "type": p[5], "q": float(p[8])})
        elif sec == "BOND" and len(p) >= 4:
            bonds.append((int(p[1]), int(p[2]), p[3]))
    return {"atoms": atoms, "bonds": bonds}


def write_mol2(path: Path, unit: str, atoms: list, bonds: list) -> None:
    out = ["@<TRIPOS>MOLECULE", unit,
           f"{len(atoms):5d}{len(bonds):6d}{1:6d}{0:6d}{0:6d}", "SMALL",
           "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    for i, a in enumerate(atoms, 1):
        out.append(f"{i:7d} {a['name']:<4}{a['x']:14.4f}{a['y']:10.4f}"
                   f"{a['z']:10.4f} {a['type']:<6}{1:5d} {unit:<4}"
                   f"{a['q']:14.6f}")
    out.append("@<TRIPOS>BOND")
    for i, (a, b, t) in enumerate(bonds, 1):
        out.append(f"{i:6d}{a:5d}{b:5d} {t}")
    out += ["@<TRIPOS>SUBSTRUCTURE",
            f"     1 {unit:<4}        1 TEMP              0 ****  ****    0 ROOT",
            ""]
    path.write_text("\n".join(out))


def rename_frcmod(text: str, tmap: dict) -> str:
    """Renames the types of the key field (the first 2/5/8/11 columns) of
    every parameter line; numbers and comments are copied byte for byte."""
    width = {"MASS": 1, "BOND": 2, "ANGL": 3, "ANGLE": 3, "DIHE": 4,
             "IMPR": 4, "IMPROPER": 4, "NONB": 1, "NONBON": 1}
    out, sec = [], None
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if i == 0 or not s:
            out.append(line)
            continue
        if s in width:
            sec = s
            out.append(line)
            continue
        if sec is None:
            out.append(line)
            continue
        n = width[sec]
        if n == 1:
            # MASS / NONB: one type, which MCPB writes indented in NONB (the
            # (2X,A2,...) format of parm.dat; F298): the first token is the
            # key, whatever its indentation
            m = re.match(r"(\s*)(\S+)(.*)$", line)
            t = m.group(2)
            new = tmap.get(t, t)
            if len(new) != len(t):
                raise SystemExit(f"type {t} -> {new} changes the columns")
            out.append(m.group(1) + new + m.group(3))
            continue
        key_len = 3 * n - 1
        key = line[:key_len]
        parts = key.split("-")
        if len(parts) != n:
            raise SystemExit(f"unexpected line in {sec}: {line!r}")
        new = "-".join(tmap.get(p.strip(), p.strip()).ljust(2) for p in parts)
        out.append(new + line[key_len:])
    return "\n".join(out) + "\n"


def main(run: str, cluster: str, state: str, out: str) -> int:
    d, pkg = Path(run), Path(out)
    unit, cys_prefix, letter = NAMES[(cluster, state)]
    smap = json.loads((d / "site_map.json").read_text())
    tl = read_tleap_in(d / "SITE_tleap.in")
    mcpb_res = {}
    for line in (d / "SITE_mcpbpy.pdb").read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            mcpb_res[int(line[22:26])] = line[17:20].strip()
    unit_file = dict(tl["mol2"])
    clus = {int(k): v for k, v in smap["cluster"].items()}
    prot = {int(k): v for k, v in smap["protein"].items()}
    # --- cluster atoms, in CCD-name order (Fe first)
    order = sorted(clus, key=lambda r: (not clus[r].startswith("FE"), clus[r]))
    tmap, catoms = {}, []
    n_fe = n_s = 0
    for r in order:
        m = read_mol2(d / unit_file[mcpb_res[r]])
        (a,) = m["atoms"]
        if clus[r].startswith("FE"):
            n_fe += 1
            new = f"{letter}{n_fe}"
        else:
            n_s += 1
            new = f"{letter}{3 + n_s}"
        if a["type"] in tmap:
            raise SystemExit(f"type {a['type']} shared by two cluster atoms")
        tmap[a["type"]] = new
        catoms.append(dict(a, name=clus[r], type=new, res=r))
    idx = {c["res"]: i for i, c in enumerate(catoms, 1)}
    cbonds, cys_fe = [], {}
    for ra, xa, rb, xb in tl["bonds"]:
        if ra in clus and rb in clus:
            cbonds.append((idx[ra], idx[rb], "1"))
        elif (ra in clus) != (rb in clus):
            c, p, xp = (ra, rb, xb) if ra in clus else (rb, ra, xa)
            if xp != "SG":
                raise SystemExit(f"cluster bonded to {p}.{xp}")
            cys_fe[p] = clus[c]
    pkg.mkdir(parents=True, exist_ok=True)
    write_mol2(pkg / f"{unit}.mol2", unit,
               [{k: v for k, v in c.items() if k != "res"} for c in catoms],
               cbonds)
    # --- Cys units, in sequence order
    cys = sorted(cys_fe, key=lambda r: prot[r]["resseq"])
    mol2_list, aminos, cys_info = [(unit, f"{unit}.mol2")], [], []
    for i, r in enumerate(cys, 1):
        m = read_mol2(d / unit_file[mcpb_res[r]])
        cu = f"{cys_prefix}{i}"
        sg = next(a for a in m["atoms"] if a["name"] == "SG")
        new = f"{letter}{'abcd'[i - 1]}"
        tmap[sg["type"]] = new
        atoms = [dict(a, type=new if a["name"] == "SG" else a["type"])
                 for a in m["atoms"]]
        write_mol2(pkg / f"{cu}.mol2", cu, atoms, m["bonds"])
        mol2_list.append((cu, f"{cu}.mol2"))
        aminos.append(cu)
        cys_info.append({"unit": cu, "fe": cys_fe[r], "type": new,
                         "resseq": prot[r]["resseq"]})
    left = [t for t, _, _ in tl["types"] if t not in tmap]
    if left:
        raise SystemExit(f"MCPB types not mapped: {left}")
    frc_name = f"{unit}.frcmod"
    frc = rename_frcmod((d / "SITE_mcpbpy.frcmod").read_text(), tmap)
    (pkg / frc_name).write_text(frc)
    # --- r0 of the Fe-S bonds, read back from the renamed frcmod
    r0 = {}
    sec = None
    for line in frc.splitlines():
        s = line.strip()
        if s in ("BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "NONB", "MASS"):
            sec = s
            continue
        if sec == "BOND" and re.match(r"^\S{1,2}\s?-\S{1,2}", line):
            a, b = (x.strip() for x in line[:5].split("-"))
            r0[frozenset((a, b))] = float(line[5:].split()[1])
    by_type = {c["type"]: c["name"] for c in catoms}
    fe_s = {}
    for a, b, _ in cbonds:
        fa, sb = catoms[a - 1], catoms[b - 1]
        if not fa["name"].startswith("FE"):
            fa, sb = sb, fa
        fe_s[f"{fa['name']}-{sb['name']}"] = r0[frozenset((fa["type"],
                                                           sb["type"]))]
    for c in cys_info:
        fe_type = next(t for t, n in by_type.items() if n == c["fe"])
        c["r0"] = r0[frozenset((fe_type, c["type"]))]
    types = [[tmap[t], e, h] for t, e, h in tl["types"]]
    total = sum(a["q"] for a in catoms) + sum(
        a["q"] for cu, f in mol2_list[1:] for a in read_mol2(pkg / f)["atoms"])
    qm = d / "psi4_mcpb.json"
    site = {"cluster": cluster, "state": state, "unit": unit,
            "charge": round(total, 4), "mol2": mol2_list,
            "aminoacidos": aminos, "frcmod": [frc_name], "tipos": types,
            "fe_s_r0": fe_s, "cys": cys_info, "type_map": tmap,
            "cita": CITATION,
            "derivacion": {"pdb": smap["pdb"], "chain": smap["chain"],
                           "qm": json.loads(qm.read_text()) if qm.exists()
                           else None}}
    (pkg / "site.json").write_text(json.dumps(site, indent=1))
    orig = pkg / "original"
    orig.mkdir(exist_ok=True)
    for f in ["SITE.in", "SITE_tleap.in", "SITE_mcpbpy.frcmod",
              "psi4_mcpb.json", "site_map.json",
              *[f for _, f in tl["mol2"]]]:
        if (d / f).exists():
            shutil.copyfile(d / f, orig / f)
    print(json.dumps({"unit": unit, "charge": site["charge"], "fe_s_r0": fe_s,
                      "cys": cys_info, "types": tmap}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
