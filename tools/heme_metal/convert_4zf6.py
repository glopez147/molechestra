"""Converts the P450 haem package of the MCPB.py tutorial (4ZF6) into the one
molechestra uses (cofactors/published/metal/hemo-cys-4zf6/).

Why it is needed (it is not a correction of the numbers, it is a change of names):
the tutorial's haem is typed with GAFF (1) (`source leaprc.gaff`), and molechestra
loads GAFF2 for the ligand and the cofactors. GAFF and GAFF2 use the SAME type
names (c3, cc, ha...) with different values: loaded together, the last one
overrides the first and the haem would stop being the published model (or the
ligand would stop being GAFF2). It is the same kind of clash as ZAFF with ff14SB.

Fix: the 10 GAFF types of the haem (HM1) are renamed to our own types (cG...oG)
and ALL the terms that touch them are written explicitly in a frcmod. The values
are taken from the tutorial's OFFICIAL prmtop (4ZF6_solv.prmtop), which is what
the authors ran (with the gaff.dat version of the time), with
`parmed writeFrcmod`. What touches only ff14SB types (the backbone of Cys CM1)
is NOT written: the system's ff14SB provides it.

Usage (molechestra env, with parmed):
    python3 convert_4zf6.py <dir with the originals> <output dir>
The originals: HM1.mol2 CM1.mol2 FE1.mol2 4ZF6_mcpbpy.frcmod 4ZF6_solv.prmtop
(downloaded from https://ambermd.org/tutorials/advanced/tutorial20/files/mcpbpy_heme/).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

#: GAFF type of the haem -> our own type. Element and hybridisation: those that
#: AmberTools' leaprc.gaff declares for the original type (addAtomTypes).
#: Two measured conditions, not aesthetic ones:
#:  * the FIRST letter is that of the original type: tleap decides whether a bond
#:    "has hydrogen" (BONDS_INC_HYDROGEN, what SHAKE constrains) by the type, not
#:    by the element. With 'j7'/'j8' the 30 C-H of the haem were left without SHAKE.
#:  * the alphabetical order among the types is the same as among the originals
#:    (c < c2 < ... < ha < hc < o): so tleap builds the impropers with the atoms
#:    in the same order as in the tutorial's prmtop.
#: An upper-case second letter is used neither by GAFF/GAFF2 (all lower case) nor
#: by ff14SB (all upper case); G-M was chosen so as not to clash with Lipid21.
RENAME = {
    "c": ("cG", "C", "sp2"),
    "c2": ("cH", "C", "sp2"),
    "c3": ("cI", "C", "sp3"),
    "cc": ("cJ", "C", "sp2"),
    "cd": ("cK", "C", "sp2"),
    "ce": ("cL", "C", "sp2"),
    "cf": ("cM", "C", "sp2"),
    "ha": ("hG", "H", "sp3"),
    "hc": ("hH", "H", "sp3"),
    "o": ("oG", "O", "sp2"),
}
#: types that MCPB created for the site (from the tutorial's 4ZF6_tleap.in)
MCPB_TYPES = {"M1", "Y1", "Y2", "Y3", "Y4", "Y5"}
UNITS = ("HM1", "FE1", "CM1")


def rename_mol2(src: Path, dst: Path) -> None:
    """Changes ONLY the atom type column (name, coordinates and charge stay as
    in the original)."""
    out, in_atoms = [], False
    for l in src.read_text().splitlines():
        if l.startswith("@<TRIPOS>"):
            in_atoms = l.strip() == "@<TRIPOS>ATOM"
            out.append(l)
            continue
        p = l.split()
        if in_atoms and len(p) >= 9 and p[5] in RENAME:
            new = RENAME[p[5]][0]
            # the type goes in its column: it is replaced keeping the width
            m = re.match(r"^(\s*\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+)(\S+)(\s+.*)$", l)
            l = m.group(1) + new.ljust(len(m.group(2))) + m.group(3)
        out.append(l)
    dst.write_text("\n".join(out) + "\n")


def _type(a) -> str:
    """Type of a prmtop atom with the rename applied."""
    if a.residue.name == "HM1" and a.type in RENAME:
        return RENAME[a.type][0]
    return a.type


def _orient(ts: tuple) -> tuple:
    """A single form per term (A-B == B-A), the one tleap uses when reading."""
    return min(ts, tuple(reversed(ts)))


def frcmod_from_prmtop(prmtop: Path, dst: Path) -> dict:
    """Writes ALL the terms that touch one of our own types (j*, M1, Y*) with
    the precision of the prmtop (parmed writeFrcmod rounds r0 to 3 decimals:
    2.3197 -> 2.320). Returns a summary for the README/test. Aborts if the same
    term appears with two different values (it would not be a 1:1 rename)."""
    import parmed
    parm = parmed.load_file(str(prmtop))
    own = {v[0] for v in RENAME.values()} | MCPB_TYPES
    ours = [a for a in parm.atoms if a.residue.name in UNITS]
    if not ours:
        raise SystemExit("the prmtop has no HM1/FE1/CM1")
    mass, lj, bonds, angs, dihs, imps = {}, {}, {}, {}, {}, {}

    def put(d, k, v, what):
        if k in d and d[k] != v:
            raise SystemExit(f"{what} {k}: two values {d[k]} / {v}")
        d[k] = v

    for a in ours:
        t = _type(a)
        if t in own:
            put(mass, t, round(a.mass, 4), "MASS")
            put(lj, t, (round(a.rmin, 6), round(a.epsilon, 8)), "NONB")
    for b in parm.bonds:
        ts = (_type(b.atom1), _type(b.atom2))
        if own & set(ts) and (b.atom1 in ours or b.atom2 in ours):
            put(bonds, _orient(ts), (round(b.type.k, 4),
                                     round(b.type.req, 5)), "BOND")
    for g in parm.angles:
        ts = (_type(g.atom1), _type(g.atom2), _type(g.atom3))
        if own & set(ts):
            put(angs, _orient(ts), (round(g.type.k, 4),
                                    round(g.type.theteq, 2)), "ANGLE")
    by_quartet: dict = {}
    for d in parm.dihedrals:
        ts = (_type(d.atom1), _type(d.atom2), _type(d.atom3), _type(d.atom4))
        if not own & set(ts):
            continue
        key = (d.improper, d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx)
        by_quartet.setdefault(key, (ts, []))[1].append(
            (round(d.type.phi_k, 8), round(d.type.per, 3),
             round(d.type.phase, 2)))
    for (imp, *_), (ts, terms) in by_quartet.items():
        terms = tuple(sorted(terms, key=lambda x: x[1]))
        if imp:
            put(imps, ts, terms, "IMPR")
        else:
            put(dihs, _orient(ts), terms, "DIHE")

    f = lambda ts: "-".join(x.ljust(2) for x in ts)
    # The title line is the first line of the HEMO_4ZF6.frcmod already published
    # in molechestra/cofactors/, and re-running this script has to reproduce that
    # file byte for byte: the two were translated together (F891).
    out = ["P450 haem (high-spin Fe(III), axial Cys), MCPB.py tutorial "
           "4ZF6 (Li & Merz); GAFF types of the haem renamed (cG-cM, hG, hH, oG) by "
           "molechestra, values from 4ZF6_solv.prmtop", "MASS"]
    out += [f"{t:<2}  {m:10.4f}" for t, m in sorted(mass.items())]
    out += ["", "BOND"]
    out += [f"{f(k)}  {v[0]:10.4f}  {v[1]:9.5f}" for k, v in sorted(bonds.items())]
    out += ["", "ANGLE"]
    out += [f"{f(k)}  {v[0]:10.4f}  {v[1]:10.4f}" for k, v in sorted(angs.items())]
    out += ["", "DIHE"]
    for k, terms in sorted(dihs.items()):
        for i, (pk, per, phase) in enumerate(terms):
            sign = -1 if i < len(terms) - 1 else 1
            out.append(f"{f(k)}   1  {pk:12.8f}  {phase:9.4f}  "
                       f"{sign * per:6.1f}")
    out += ["", "IMPROPER"]
    for k, terms in sorted(imps.items()):
        for pk, per, phase in terms:
            out.append(f"{f(k)}      {pk:12.8f}  {phase:9.4f}  {per:6.1f}")
    out += ["", "NONBON"]
    out += [f"  {t:<2}  {v[0]:12.6f}  {v[1]:12.8f}" for t, v in sorted(lj.items())]
    dst.write_text("\n".join(out) + "\n\n")
    return {"mass": len(mass), "bond": len(bonds), "angle": len(angs),
            "dihe": len(dihs), "impr": len(imps), "nonb": len(lj)}


def main(src: str, dst: str) -> None:
    s, d = Path(src), Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    rename_mol2(s / "HM1.mol2", d / "HM1.mol2")
    for f in ("CM1.mol2", "FE1.mol2"):
        (d / f).write_text((s / f).read_text())
    print(frcmod_from_prmtop(s / "4ZF6_solv.prmtop", d / "HEMO_4ZF6.frcmod"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
