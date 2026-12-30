"""metal_external.py - a metal site with parameters the USER brings.

`--metal-site-params DIR`. Some published parameter sets cannot be shipped in
`cofactors/published/` because they are not free (the project only carries
public packages downloadable without registration). Shahrokh et al. 2012
(P450 heme with O2 or compound I) is the case that motivated this: whoever has
the files can use them; molechestra does not redistribute them.

DIR holds the user's `.mol2`/`.frcmod` files and a manifest `site.json`:

    {
      "name": "p450-dioxy",
      "citation": "Shahrokh K, Orendt A, Yost GS, Cheatham TE III. J Comput Chem 33 (2012) 119-133",
      "doi": "10.1002/jcc.21922",
      "state": "Fe(II)-O2 (DIOXY)",
      "charge": -3,
      "gaff": "gaff",
      "frcmod": ["DIOXY.frcmod"],
      "atom_types": [["fe", "Fe", "sp3"], ["oa", "O", "sp2"], ["ob", "O", "sp2"]],
      "units": [
        {"unit": "HEM", "mol2": "HEM.mol2", "from": ["A:417", "A:418"]},
        {"unit": "CYP", "mol2": "CYP.mol2", "residue": "A:357"}
      ],
      "bonds": [["CYP@SG", "HEM@FE"]]
    }

  * `from`: HETATM groups of the crystal (CHAIN:NUM) whose heavy atoms make the
    unit (the heme and its O2 in one unit, as Shahrokh's HEM.mol2);
  * `residue`: a protein residue the unit replaces (its .mol2 has no head/tail:
    tleap gets them as with the published packages);
  * `gaff`: which GAFF the lower-case types are from. With "gaff" (GAFF 1)
    those types are RENAMED (first letter kept, second one an upper-case letter
    in the same alphabetical order, the rule of the 4ZF6 package) and every
    gaff.dat line of those types is copied, wildcards included (no parmchk2):
    molechestra loads GAFF2 for the ligand and both use the same names with
    different values;
  * `atom_types`: element and hybridisation of the types that are neither
    GAFF nor ff14SB (tleap needs them; they are not guessed).

What is checked before building anything: the files exist, the heavy-atom
names of every unit are those of the crystal (no more, no fewer), the charges
of the units add up to `charge` and that is an integer, and every type has a
known element. The files are copied into the work dir (the run does not depend
on DIR) with their sha256, and 'methods' writes the citation, "parameters
provided by the user, not distributed with molechestra" and the hashes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path

from . import mol2io, reskey
from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

MANIFEST = "site.json"
PACKAGE = "externo"
#: ff14SB/parm10 types are upper case; GAFF and GAFF2 lower case
_SECTIONS = ("MASS", "BOND", "ANGLE", "ANGL", "DIHE", "DIHEDRAL", "IMPROPER",
             "IMPR", "NONBON", "NONB")


def _key(spec: str) -> tuple[str, int, str]:
    m = re.fullmatch(r"\s*([^:\s]+):(-?\d+)([A-Za-z]?)\s*", str(spec))
    if not m:
        raise PreflightError(f"--metal-site-params: '{spec}' is not "
                             "CHAIN:NUM.")
    return m.group(1), int(m.group(2)), m.group(3)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_h(name: str, atype: str) -> bool:
    return atype[:1] in ("h", "H") or name[:1] == "H"


def load(directory: Path) -> dict:
    """The manifest, with every file checked to exist."""
    d = Path(directory)
    f = d / MANIFEST
    if not f.is_file():
        raise PreflightError(f"--metal-site-params {d}: {MANIFEST} is missing "
                             "(see the MANUAL for its format).")
    try:
        m = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise PreflightError(f"--metal-site-params: {f} is not valid JSON "
                             f"({e}).") from None
    for k in ("name", "citation", "charge", "units"):
        if k not in m:
            raise PreflightError(f"--metal-site-params: {f} has no '{k}'.")
    if m.get("gaff") not in (None, "gaff", "gaff2"):
        raise PreflightError("--metal-site-params: 'gaff' is 'gaff' (GAFF 1) "
                             "or 'gaff2'.")
    files = ([u["mol2"] for u in m["units"]] + list(m.get("frcmod", []))
             + ([m["gaff_dat"]] if m.get("gaff_dat") else []))
    missing = [x for x in files if not (d / x).is_file()]
    if missing:
        raise PreflightError(f"--metal-site-params: missing in {d}: "
                             f"{missing}.")
    m["_dir"] = str(d)
    return m


def build_site(m: dict, everything: list):
    """The Site (metalsites.Site) of the user's parameters, after checking
    them against the crystal. Returns (site, crystal keys it consumes)."""
    from .metalsites import Site
    d = Path(m["_dir"])
    het: dict[tuple, list] = {}
    prot: dict[tuple, list] = {}
    for a in everything:
        k = reskey.of(a)
        (het if a.record == "HETATM" else prot).setdefault(k, []).append(a)
    total = 0.0
    residues, ligands, consume, unit_index = [], [], [], {}
    elem_of = type_elements(m)
    protein_units = []
    for u in m["units"]:
        atoms, _ = mol2io.read(d / u["mol2"])
        total += sum(a["charge"] for a in atoms)
        heavy = {a["name"] for a in atoms if not _is_h(a["name"], a["type"])}
        if "from" in u:
            xtal = []
            for spec in u["from"]:
                k = _key(spec)
                if k not in het:
                    raise StageError(f"[separate] {m['name']}: {spec} is not a "
                                     "HETATM group of the structure.")
                xtal += [a for a in het[k] if (a.element or "").strip()
                         .upper() != "H"]
                consume.append([k[0], k[1], k[2], het[k][0].resname])
            names = [a.name for a in xtal]
            if len(names) != len(set(names)):
                raise StageError(f"[separate] {m['name']}: the groups "
                                 f"{u['from']} repeat atom names; they cannot "
                                 f"make the unit {u['unit']}.")
            _same(m, u["unit"], heavy, set(names))
            _same_elements(m, u["unit"], atoms, elem_of, xtal)
            _same_bonds(m, u["unit"], d / u["mol2"], xtal)
            unit_index[u["unit"]] = len(residues)
            residues.append({"resname": u["unit"], "atoms": [
                {"name": a.name, "element": (a.element or a.name[:1]).strip()
                 .upper(), "x": a.x, "y": a.y, "z": a.z} for a in xtal]})
        elif "residue" in u:
            k = _key(u["residue"])
            if k not in prot:
                raise StageError(f"[separate] {m['name']}: {u['residue']} is "
                                 "not a protein residue of the structure.")
            _same(m, u["unit"], heavy, {a.name for a in prot[k] if
                                        (a.element or "").strip().upper()
                                        != "H" and a.name != "OXT"})
            _same_elements(m, u["unit"], atoms, elem_of, prot[k])
            _same_bonds(m, u["unit"], d / u["mol2"], prot[k])
            protein_units.append((u["unit"], k, prot[k][0].resname))
        else:
            raise PreflightError(f"--metal-site-params: unit {u['unit']} needs "
                                 "'from' (HETATM groups) or 'residue'.")
    if abs(total - round(total)) > 1e-3 or round(total) != int(m["charge"]):
        raise StageError(
            f"[separate] {m['name']}: the charges of the units add up to "
            f"{total:.4f} and the manifest says {m['charge']}: they have to be "
            "the same integer (the charge of the state you declare).")
    for a_spec, b_spec in m.get("bonds", []):
        (ua, xa), (ub, xb) = (s.split("@") for s in (a_spec, b_spec))
        if ua in unit_index and ub in unit_index:
            ligands.append({"clase": "X", "unidad": None, "atom": xb,
                            "residuo_extra": unit_index[ub],
                            "metal_residuo": unit_index[ua],
                            "metal_atom": xa, "dist": None})
            continue
        if ub in unit_index:
            (ua, xa), (ub, xb) = (ub, xb), (ua, xa)
        if ua not in unit_index:
            raise StageError(f"[separate] {m['name']}: the bond {a_spec}-"
                             f"{b_spec} does not touch a HETATM unit.")
        pu = next((p for p in protein_units if p[0] == ub), None)
        if pu is None:
            raise StageError(f"[separate] {m['name']}: unit {ub} of the bond "
                             f"{a_spec}-{b_spec} is not in 'units'.")
        from .metalsites import AXIAL_CLASS
        ligands.append({"chain": pu[1][0], "resseq": pu[1][1],
                        "icode": pu[1][2], "resname_cristal": pu[2],
                        "clase": AXIAL_CLASS.get((pu[2], xb), "X"),
                        "unidad": ub, "atom": xb,
                        "metal_residuo": unit_index[ua], "metal_atom": xa,
                        "dist": None})
    return Site(package=PACKAGE,
                description=f"{m['name']} ({m.get('state', '')}; parameters "
                            "provided by the user)",
                charge=int(m["charge"]), residues=residues, ligands=ligands,
                consume=consume), consume


def _same_elements(m: dict, unit: str, atoms: list, elem_of: dict,
                   xtal: list) -> None:
    """The element of every heavy atom of the .mol2 (from its type) has to be
    that of the crystal atom with the same name: a name alone can hide another
    atom (an O1 of the O2 against an O1 of a sulphate)."""
    by_name = {a.name: (a.element or a.name[:1]).strip().upper() for a in xtal}
    unknown = sorted({a["type"] for a in atoms if a["type"] not in elem_of})
    if unknown:
        raise StageError(f"[separate] {m['name']}: types {unknown} of {unit} "
                         "have no known element: declare them in "
                         "'atom_types' or say which GAFF they are ('gaff').")
    bad = [f"{a['name']}: .mol2 {elem_of[a['type']]}, crystal "
           f"{by_name[a['name']]}" for a in atoms
           if not _is_h(a["name"], a["type"]) and a["name"] in by_name
           and elem_of[a["type"]] != by_name[a["name"]]]
    if bad:
        raise StageError(f"[separate] {m['name']}: the elements of {unit} do "
                         f"not match the crystal ({'; '.join(bad)}).")


def _same_bonds(m: dict, unit: str, mol2: Path, xtal: list) -> None:
    """F273: every heavy-heavy bond of the .mol2 has to be a bond in the
    crystal too (at most s10_validate.MAX_BOND apart). Names alone let through
    Shahrokh's DIOXY HEM.mol2, whose O2A/O1D are swapped against the PDB."""
    import math

    from .s10_validate import MAX_BOND
    atoms, bonds = mol2io.read(mol2)
    by_id = {a["id"]: a for a in atoms}
    pos = {a.name: (a.x, a.y, a.z) for a in xtal}
    bad = []
    for i, j, _ in bonds:
        a, b = by_id.get(i), by_id.get(j)
        if (not a or not b or _is_h(a["name"], a["type"])
                or _is_h(b["name"], b["type"])
                or a["name"] not in pos or b["name"] not in pos):
            continue
        dist = math.dist(pos[a["name"]], pos[b["name"]])
        if dist > MAX_BOND:
            bad.append(f"{a['name']}-{b['name']} {dist:.2f} A")
    if bad:
        raise StageError(
            f"[separate] {m['name']}: bonds of {unit} that are not bonds in "
            f"the crystal (> {MAX_BOND} A): {'; '.join(bad)}. The atom names "
            "of the .mol2 do not follow the structure (swapped names?): fix "
            "the names in your copy of the file.")


def _same(m: dict, unit: str, mol2_heavy: set, xtal_heavy: set) -> None:
    if mol2_heavy != xtal_heavy:
        raise StageError(
            f"[separate] {m['name']}: the heavy atoms of {unit} do not match "
            f"the crystal. Only in the .mol2: {sorted(mol2_heavy - xtal_heavy)}"
            f"; only in the crystal: {sorted(xtal_heavy - mol2_heavy)}.")


# --------------------------------------------------------------------------- #
# GAFF 1 types: renamed so that they live next to GAFF2                        #
# --------------------------------------------------------------------------- #
def _amber_dat(name: str) -> Path:
    home = os.environ.get("AMBERHOME") or os.environ.get("CONDA_PREFIX") or "."
    return Path(home) / "dat" / "leap" / name


def gaff1_types() -> dict[str, tuple[str, str]]:
    """{type: (element, hybridisation)} of the addAtomTypes of leaprc.gaff."""
    f = _amber_dat("cmd/leaprc.gaff")
    if not f.exists():
        raise StageError(f"[separate] I cannot read {f} (AMBERHOME?): it "
                         "gives the elements of the GAFF 1 types.")
    return {t: (e, h) for t, e, h in re.findall(
        r'\{\s*"(\S+)"\s+"(\S+)"\s+"(\S+)"\s*\}', f.read_text())}


def _leaprc_types(rc: str) -> dict[str, tuple[str, str]]:
    f = _amber_dat(rc)
    if not f.exists():
        return {}
    return {t: (e, h) for t, e, h in re.findall(
        r'\{\s*"(\S+)"\s+"(\S+)"\s+"(\S+)"\s*\}', f.read_text())}


def type_elements(m: dict) -> dict[str, str]:
    """{type: ELEMENT} for every type the user's units may carry: the declared
    ones, those of the GAFF the manifest names and those of ff14SB (all read
    from the AmberTools leaprc files, not written here)."""
    out = {t: e for t, (e, _) in _leaprc_types(
        "cmd/leaprc.protein.ff14SB").items()}
    rc = {"gaff": "cmd/leaprc.gaff", "gaff2": "cmd/leaprc.gaff2"}.get(
        m.get("gaff"))
    if rc:
        out.update({t: e for t, (e, _) in _leaprc_types(rc).items()})
    out.update({t: e for t, e, _ in m.get("atom_types", [])})
    return {t: e.upper() for t, e in out.items()}


def gaff2_types() -> set[str]:
    """The types of the addAtomTypes of leaprc.gaff2."""
    f = _amber_dat("cmd/leaprc.gaff2")
    if not f.exists():
        raise StageError(f"[separate] I cannot read {f} (AMBERHOME?).")
    return set(re.findall(r'\{\s*"(\S+)"\s+"\S+"\s+"\S+"\s*\}',
                          f.read_text()))


def rename_map(types: set[str], taken: set[str] = frozenset()
               ) -> dict[str, str]:
    """GAFF 1 type -> new name: the first letter kept, the second an upper-case
    letter from G on, in the alphabetical order of the originals (the rule of
    the 4ZF6 package: tleap decides "bond with H" by the first letter and orders
    the atoms of the impropers by type), skipping names already `taken` (4ZF6
    uses cG..., Lipid21 hL, oH...)."""
    out = {}
    for first in sorted({t[0] for t in types}):
        letters = [c for c in "GHIJKLMNOPQRSTUVWXYZ"
                   if first + c not in taken]
        group = sorted(t for t in types if t[0] == first)
        if len(group) > len(letters):
            raise StageError("[separate] too many GAFF types starting with "
                             f"'{first}' to rename.")
        for t, c in zip(group, letters):
            out[t] = first + c
    return out


def _types_of(sec: str, line: str) -> list[str]:
    """Types of a frcmod/parm line of section `sec` (X included)."""
    if sec in ("MASS", "NONBON", "NONB"):
        s = line.split()
        return s[:1]
    n = {"BOND": 2, "ANGLE": 3, "ANGL": 3, "DIHE": 4, "DIHEDRAL": 4,
         "IMPROPER": 4, "IMPR": 4}[sec]
    return [x.strip() for x in line[:3 * n - 1].split("-")]


def _rename_line(sec: str, line: str, ren: dict[str, str]) -> str:
    if sec in ("MASS", "NONBON", "NONB"):
        m = re.match(r"(\s*)(\S+)(.*)", line)
        if not m:
            return line
        new = ren.get(m.group(2), m.group(2))
        return m.group(1) + new.ljust(len(m.group(2))) + m.group(3)
    n = {"BOND": 2, "ANGLE": 3, "ANGL": 3, "DIHE": 4, "DIHEDRAL": 4,
         "IMPROPER": 4, "IMPR": 4}[sec]
    field = 3 * n - 1
    parts = line[:field].split("-")
    return "-".join(f"{ren.get(x.strip(), x.strip()):<2}"
                    for x in parts) + line[field:]


def _rename_frcmod(text: str, ren: dict[str, str]) -> str:
    out, sec = [], None
    for line in text.splitlines():
        s = line.strip().upper()
        if s in _SECTIONS:
            sec = s
            out.append(line)
            continue
        if sec is None or not line.strip():
            out.append(line)
            if not line.strip():
                sec = None
            continue
        out.append(_rename_line(sec, line, ren))
    return "\n".join(out) + "\n"


def gaff1_terms(types: set[str], ren: dict[str, str],
                dat: Path | None = None) -> tuple[str, str]:
    """(frcmod text, gaff.dat version line) with EVERY line of gaff.dat whose
    types (wildcards X allowed) are all in `types`, renamed. It is gaff.dat
    itself, wildcards included, not parmchk2 analogies: tleap reads the same
    numbers it would read with leaprc.gaff (scientific review of 2026-11-23:
    `parmchk2 -a Y` added 20 impropers and explicit torsions that shadowed the
    user's X-cg-cc-X)."""
    f = Path(dat) if dat else _amber_dat("parm/gaff.dat")
    if not f.exists():
        raise StageError(f"[separate] I cannot read {f} (AMBERHOME?).")
    lines = f.read_text(errors="replace").splitlines()
    version = lines[0].strip()
    blocks, cur = [], []
    for line in lines[1:]:
        if line.strip().upper().startswith("MOD4"):
            blocks.append(cur)
            blocks.append(["MOD4"])
            cur = []
            continue
        if not line.strip():
            blocks.append(cur)
            cur = []
            continue
        if line.strip().upper() == "END":
            break
        cur.append(line)
    blocks.append(cur)
    # gaff.dat order, one blank line between each (empty blocks are kept: the
    # position is what says which section it is): MASS; hydrophilic line +
    # BOND; ANGLE; DIHE; IMPROPER;
    # (H-bond, equivalences); MOD4; NONBON
    mass, bond, angle, dihe, impr = (blocks[0], blocks[1][1:], blocks[2],
                                     blocks[3], blocks[4])
    i = next(k for k, b in enumerate(blocks) if b == ["MOD4"])
    nonbon = blocks[i + 1]
    ok = types | {"X"}
    out = ["gaff.dat lines for the renamed GAFF 1 types (molechestra "
           f"metal_external, {version})"]
    for name, block in (("MASS", mass), ("BOND", bond), ("ANGLE", angle),
                        ("DIHE", dihe), ("IMPROPER", impr),
                        ("NONBON", nonbon)):
        out.append(name)
        for line in block:
            ty = _types_of(name, line)
            if ty and all(x in ok for x in ty) and any(x != "X" for x in ty):
                out.append(_rename_line(name, line, ren))
        out.append("")
    return "\n".join(out) + "\n", version


def _taken_types() -> set[str]:
    """Types already defined by what molechestra can load next to a user site: the
    published metal packages (4ZF6 renames GAFF types to cG...), Lipid21 and
    GAFF2."""
    from .metalsites import PACKAGES
    taken = {x[0] for pq in PACKAGES.values() for x in pq.get("tipos", [])}
    for rc in ("cmd/leaprc.lipid21", "cmd/leaprc.gaff2"):
        f = _amber_dat(rc)
        if f.exists():
            taken |= set(re.findall(r'\{\s*"(\S+)"\s+"\S+"\s+"\S+"\s*\}',
                                    f.read_text()))
    return taken


def _ff_only_terms(frcmod: Path) -> list[str]:
    """Lines of a user frcmod whose types are all upper case (ff14SB-like):
    loaded after the protein force field they would change it for the whole
    protein (the same trap as parmchk2 over a peptide)."""
    out, sec = [], None
    for line in frcmod.read_text(errors="replace").splitlines():
        s = line.strip().upper()
        if s in _SECTIONS:
            sec = s
            continue
        if sec is None or not line.strip():
            if not line.strip():
                sec = None
            continue
        ty = [x for x in _types_of(sec, line) if x != "X"]
        if ty and all(x[:1].isupper() for x in ty):
            out.append(line.strip())
    return out


def install(m: dict, work: Path) -> dict:
    """Copies the user's files into work/metal_externo/<name>/, renames the
    GAFF 1 types if needed, and returns the package spec tleap loads (with
    the sha256 of the ORIGINAL files, for 'methods')."""
    src = Path(m["_dir"])
    dest = Path(work) / "metal_externo" / m["name"]
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {f: sha256(src / f) for f in
              [u["mol2"] for u in m["units"]] + list(m.get("frcmod", []))
              + ([m["gaff_dat"]] if m.get("gaff_dat") else []) + [MANIFEST]}
    for f in hashes:
        shutil.copyfile(src / f, dest / f)
    declared = {t: (e, h) for t, e, h in m.get("atom_types", [])}
    types = set()
    for u in m["units"]:
        types |= {a["type"] for a in mol2io.read(dest / u["mol2"])[0]}
    frcmods = list(m.get("frcmod", []))
    gaff_version = None
    tipos = [list(v) for v in ([t, *declared[t]] for t in sorted(declared))]
    clash = {f: _ff_only_terms(dest / f) for f in frcmods}
    clash = {f: v for f, v in clash.items() if v}
    if clash:
        raise StageError(
            f"[separate] {m['name']}: {clash} redefine terms made only of "
            "ff14SB-like types: loaded after the protein force field they would "
            "change them for the WHOLE protein. Take them out of the frcmod "
            "(or rename those types in your files).")
    if m.get("gaff") == "gaff":
        g1 = gaff1_types()
        lower = {t for t in types if t in g1 and t not in declared}
        ren = rename_map(lower, _taken_types() | set(declared))
        # F272: the gaff.dat the parameters were derived with, if the user
        # brings it (`gaff_dat` in the manifest); otherwise the installed one,
        # and it is said loudly: 1.4 (2010) and 1.81 (2017) differ by up to
        # 8.6 degrees in the porphyrin angles of Shahrokh's heme
        user_dat = (dest / m["gaff_dat"]) if m.get("gaff_dat") else None
        text, version = gaff1_terms(lower, ren, user_dat)
        if user_dat is None:
            LOG.warning("separate: %s: the GAFF 1 terms come from the "
                        "INSTALLED gaff.dat (%s). If the parameters were "
                        "derived with another version, give that file as "
                        "'gaff_dat' in site.json: between versions the bonds "
                        "and angles change (F272).", m["name"], version)
        (dest / "gaff1_terms.frcmod").write_text(text)
        for f in frcmods:
            q = dest / f
            q.write_text(_rename_frcmod(q.read_text(), ren))
        for u in m["units"]:
            atoms, bonds = mol2io.read(dest / u["mol2"])
            for a in atoms:
                a["type"] = ren.get(a["type"], a["type"])
            mol2io.write(dest / u["mol2"], atoms, bonds, u["unit"])
        # gaff.dat first, the user's frcmod after (it wins where both say)
        frcmods = ["gaff1_terms.frcmod"] + frcmods
        tipos += [[ren[t], *g1[t]] for t in sorted(ren)]
        gaff_version = version
        LOG.info("separate: %s: GAFF 1 types renamed so that they do not "
                 "collide with GAFF2 (%s): %s", m["name"], version,
                 ", ".join(f"{a}->{b}" for a, b in sorted(ren.items())))
    # upper case: ff14SB/parm10 types; lower case: those of the declared
    # GAFF, or declared in atom_types. Anything else has no element.
    if m.get("gaff") == "gaff":
        known = set(gaff1_types())
    elif m.get("gaff") == "gaff2":
        known = gaff2_types()
    else:
        known = set()
    unknown = sorted(t for t in types if t[:1].islower()
                     and t not in declared and t not in known)
    if unknown:
        raise StageError(f"[separate] {m['name']}: types {unknown} have no "
                         "known element: declare them in 'atom_types' or say "
                         "which GAFF they are ('gaff').")
    return {"dir": dest.resolve().as_posix(), "prep": [],
            "mol2": [[u["unit"], u["mol2"]] for u in m["units"]],
            "aminoacidos": [u["unit"] for u in m["units"] if "residue" in u],
            "frcmod": frcmods, "tipos": tipos,
            "cita": m["citation"], "doi": m.get("doi"),
            "estado": m.get("state"), "sha256": hashes,
            "gaff1": gaff_version,
            # residue units whose CA is not ff14SB's CX (Shahrokh's CYP: CT):
            # they miss the ff14SB backbone corrections, 'methods' says so
            "ca_no_cx": [u["unit"] for u in m["units"] if "residue" in u
                         and any(a["name"] == "CA" and a["type"] != "CX"
                                 for a in mol2io.read(dest / u["mol2"])[0])]}
