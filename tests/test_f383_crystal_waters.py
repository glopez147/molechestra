"""F383: the O of the kept crystallographic waters are restrained like the
solute in mini/heat/eq (not in the last, unrestrained eq stage).

Before: `restraint_mask` was '!:WAT,<cation>,<anion>' and the crystal waters
(written as WAT by separate/assemble) were left free although its docstring
said otherwise; in the 1CA2 control A (PROJECT.md §12.16) the Zn water left the
site during eq2 in the three replicas. The mask was also copied by hand into
mini.in.tmpl, heat.in.tmpl and openmm_md.py.tmpl.
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path

import pytest

from molechestra import pdbio
from molechestra.errors import PreflightError, StageError

# --------------------------------------------------------------------------- #
# A tiny solvated system, written the way tleap writes it                      #
# --------------------------------------------------------------------------- #
#: (resname, [(atom name, element, xyz in the frame of complex.pdb)])
#: the crystal water is residue 5 (1-based): after the solute AND the salt,
#: as tleap leaves it (measured on 1CA2: protein 1-256, ZN 257, salt
#: 258-305, first WAT 306).
_ALA = [("N", "N", (1.458, 0.000, 0.000)), ("H", "H", (1.9, 0.8, 0.1)),
        ("CA", "C", (0.000, 0.000, 0.000)), ("CB", "C", (-0.53, 1.42, 0.0)),
        ("C", "C", (-0.55, -0.80, 1.18)), ("O", "O", (-1.20, -1.83, 1.00))]
_ZN = [("ZN", "Zn", (2.50, 2.10, -1.30))]
_XTAL_O = (3.90, 3.40, -0.20)
_XTAL = [("O", "O", _XTAL_O), ("H1", "H", (4.4, 3.9, 0.4)),
         ("H2", "H", (3.2, 4.0, -0.6))]
_BOX1 = [("O", "O", (9.0, 9.0, 9.0)), ("H1", "H", (9.5, 9.6, 9.3)),
         ("H2", "H", (8.3, 9.4, 8.6))]
_BOX2 = [("O", "O", (-8.0, 7.0, 6.0)), ("H1", "H", (-7.5, 7.6, 6.3)),
         ("H2", "H", (-8.7, 7.4, 5.6))]


def _system(extra_box: int = 0):
    res = [("ALA", _ALA), ("ZN", _ZN), ("Na+", [("Na+", "Na", (7.0, -6.0, 5.0))]),
           ("Cl-", [("Cl-", "Cl", (-7.0, 6.0, -5.0))]), ("WAT", _XTAL),
           ("WAT", _BOX1), ("WAT", _BOX2)]
    for k in range(extra_box):
        res.append(("WAT", [(n, e, (x + 3.0 * (k + 1), y, z))
                            for n, e, (x, y, z) in _BOX2]))
    return res


def _rotate(xyz, angle=0.7, shift=(31.0, 42.5, 27.25)):
    """Rotation about z and then about x, plus a translation: what solvateoct
    does to the solute (measured on 1CA2: the PDB atoms come back rotated)."""
    x, y, z = xyz
    c, s = math.cos(angle), math.sin(angle)
    x, y = c * x - s * y, s * x + c * y
    y, z = c * y - s * z, s * y + c * z
    return (x + shift[0], y + shift[1], z + shift[2])


def _write_prmtop(path: Path, residues) -> None:
    names, labels, pointers = [], [], []
    for resname, atoms in residues:
        pointers.append(len(names) + 1)
        labels.append(resname)
        names += [n for n, _e, _xyz in atoms]
    natom = len(names)
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG POINTERS", "%FORMAT(10I8)",
             f"{natom:8d}" + "       0" * 10 + f"{len(labels):8d}",
             "%FLAG ATOM_NAME", "%FORMAT(20a4)"]
    for i in range(0, natom, 20):
        lines.append("".join(f"{n:<4}" for n in names[i:i + 20]))
    lines += ["%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    for i in range(0, len(labels), 20):
        lines.append("".join(f"{r:<4}" for r in labels[i:i + 20]))
    lines += ["%FLAG RESIDUE_POINTER", "%FORMAT(10I8)"]
    for i in range(0, len(pointers), 10):
        lines.append("".join(f"{x:8d}" for x in pointers[i:i + 10]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_inpcrd(path: Path, residues, move=lambda r, n, xyz: xyz) -> None:
    vals = []
    for ri, (resname, atoms) in enumerate(residues, start=1):
        for n, _e, xyz in atoms:
            vals += list(_rotate(move(ri, n, xyz)))
    natom = len(vals) // 3
    lines = ["T", f"{natom:6d}"]
    for i in range(0, len(vals), 6):
        lines.append("".join(f"{v:12.7f}" for v in vals[i:i + 6]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_complex(path: Path, n_xtal: int = 1) -> None:
    """complex.pdb as assemble writes it: heavy solute + crystal O as WAT."""
    out, serial = [], 0
    for resname, chain, resseq, atoms in (("ALA", "A", 4, _ALA),
                                          ("ZN", "A", 301, _ZN)):
        for n, e, (x, y, z) in atoms:
            if e == "H":
                continue
            serial += 1
            out.append(pdbio.format_atom(pdbio.Atom(
                "ATOM", serial, n, resname, chain, resseq, x, y, z, e),
                serial=serial))
        out.append("TER")
    for k in range(n_xtal):
        serial += 1
        x, y, z = _XTAL_O
        out.append(pdbio.format_atom(pdbio.Atom(
            "ATOM", serial, "O", "WAT", "W", 8001 + k, x, y, z, "O"),
            serial=serial))
        out.append("TER")
    out.append("END")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _work(tmp_path, move=lambda r, n, xyz: xyz, n_xtal=1, extra_box=0):
    res = _system(extra_box)
    _write_prmtop(tmp_path / "SYS.prmtop", res)
    _write_inpcrd(tmp_path / "SYS.inpcrd", res, move)
    _write_complex(tmp_path / "complex.pdb", n_xtal)
    return tmp_path / "SYS.prmtop", tmp_path / "SYS.inpcrd", \
        tmp_path / "complex.pdb"


def _args(tmp_path, **kw):
    base = dict(output=str(tmp_path), prod_ns=1, replicas=1, ntpr=None,
                ntwr=None, ntwx=None, ntwe=None, engine="sander", seeds=None,
                no_clean=False, system_name="SYS", resname="LIG")
    base.update(kw)
    return argparse.Namespace(**base)


def _ctx(tmp_path, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    return Ctx(args=_args(tmp_path, **kw), paths=Paths(tmp_path),
               state=State(tmp_path), work=tmp_path)


def _mask_of(text: str) -> str:
    return text.split("restraintmask='", 1)[1].split("'", 1)[0]


# --------------------------------------------------------------------------- #
def test_f383_restraint_mask_holds_crystal_water_oxygens(tmp_path):
    from molechestra.s11_mdinputs import md_inputs, restraint_mask

    assert (restraint_mask("Na+", "Cl-", [306, 307, 308, 400])
            == "!:WAT,Na+,Cl-|(:306-308,400&@O)")
    # no blanks: cpptraj splits a command line on them, and `select !:WAT |
    # ...` silently kept only the first word (measured on 1CA2, F383)
    assert " " not in restraint_mask("Na+", "Cl-", [306])
    # end to end: md-inputs finds the crystal water of the prmtop (residue 5)
    # and every restrained stage carries it; the last eq stage stays free
    _work(tmp_path)
    md_inputs(_ctx(tmp_path))
    want = "!:WAT,Na+,Cl-|(:5&@O)"
    for name in ("mini1.in", "mini2.in", "mini3.in", "heat.in", "eq1.in",
                 "eq2.in", "eq3.in", "eq4.in"):
        assert _mask_of((tmp_path / name).read_text()) == want, name
    eq5 = (tmp_path / "eq5.in").read_text()
    assert "ntr=0" in eq5 and "restraintmask" not in eq5
    assert "restraintmask" not in (tmp_path / "md.in").read_text()


def test_f383_restraint_mask_unchanged_without_crystal_waters(tmp_path):
    from molechestra.s11_mdinputs import md_inputs, restraint_mask

    assert restraint_mask("Na+", "Cl-") == "!:WAT,Na+,Cl-"
    assert restraint_mask("K+", "Br-", ()) == "!:WAT,K+,Br-"
    assert restraint_mask("Na+", "Cl-", []) == "!:WAT,Na+,Cl-"
    # the same system without crystal waters in complex.pdb: the historical
    # mask, byte for byte
    _work(tmp_path, n_xtal=0)
    md_inputs(_ctx(tmp_path))
    for name in ("mini1.in", "heat.in", "eq1.in"):
        assert _mask_of((tmp_path / name).read_text()) == "!:WAT,Na+,Cl-"


def test_f383_box_water_and_salt_stay_unrestrained(tmp_path):
    from molechestra.s11_mdinputs import restrained_atoms

    prmtop, _inp, _cpx = _work(tmp_path)
    got = restrained_atoms(prmtop, "Na+", "Cl-", [5])
    # 0-based: ALA 0-5, ZN 6, Na+ 7, Cl- 8, crystal WAT 9-11 (O = 9),
    # box WAT 12-14 and 15-17
    assert got == [0, 1, 2, 3, 4, 5, 6, 9]
    # without crystal waters: only the solute
    assert restrained_atoms(prmtop, "Na+", "Cl-") == [0, 1, 2, 3, 4, 5, 6]


def test_f383_crystal_waters_located_by_coordinates_or_abort(tmp_path):
    from molechestra import xtal_waters

    prmtop, inpcrd, cpx = _work(tmp_path)
    assert xtal_waters.locate(prmtop, inpcrd, cpx)["residues"] == [5]

    # the crystal O is not where complex.pdb has it (0.5 A off): abort, do not
    # restrain a box water by mistake
    def off(r, n, xyz):
        if r == 5 and n == "O":
            return (xyz[0] + 0.5, xyz[1], xyz[2])
        return xyz
    bad = tmp_path / "bad"
    bad.mkdir()
    prmtop, inpcrd, cpx = _work(bad, move=off)
    with pytest.raises(StageError, match="crystal"):
        xtal_waters.locate(prmtop, inpcrd, cpx)

    # a solute that does not superpose (another structure): abort too
    def shuffled(r, n, xyz):
        return (xyz[1], xyz[0], xyz[2]) if r == 1 and n == "CB" else xyz
    worse = tmp_path / "worse"
    worse.mkdir()
    prmtop, inpcrd, cpx = _work(worse, move=shuffled)
    with pytest.raises(StageError, match="superpose|fit"):
        xtal_waters.locate(prmtop, inpcrd, cpx)


def test_f383_crystal_water_residue_numbers_are_one_based(tmp_path):
    from molechestra import xtal_waters
    from molechestra.s11_mdinputs import restraint_mask

    prmtop, inpcrd, cpx = _work(tmp_path, extra_box=3)
    found = xtal_waters.locate(prmtop, inpcrd, cpx)["residues"]
    # the crystal water is the 5th residue of the prmtop: an AMBER/cpptraj
    # ':5' -- not 4 (0-based), not 8001 (its PDB number)
    assert found == [5]
    assert "(:5&@O)" in restraint_mask("Na+", "Cl-", found)

    # and it is written to the work dir and recorded by validate's helper
    ctx = _ctx(tmp_path)
    got = xtal_waters.ensure(ctx, prmtop, inpcrd)
    assert got == [5]
    import json
    data = json.loads(ctx.paths.crystal_waters_json.read_text())
    assert data["residues"] == [5] and data["numbering"] == "1-based"


def test_f383_templates_use_restraint_mask_function(tmp_path):
    from molechestra.s11_mdinputs import TEMPLATES, md_inputs, restraint_mask

    for name in ("mini.in.tmpl", "heat.in.tmpl", "eq.in.tmpl",
                 "openmm_md.py.tmpl"):
        txt = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "!:WAT" not in txt, name
        # no hand-written list of solvent names either (that was the copy)
        assert '"WAT"' not in txt and "'WAT'" not in txt, name
    for name in ("mini.in.tmpl", "heat.in.tmpl"):
        assert "restraintmask='{mask}'" in (TEMPLATES / name).read_text(
            encoding="utf-8"), name
    _work(tmp_path)
    md_inputs(_ctx(tmp_path, salt_cation="K+", salt_anion="Br-"))
    want = restraint_mask("K+", "Br-", [5])
    for name in ("mini1.in", "heat.in", "eq1.in"):
        assert _mask_of((tmp_path / name).read_text()) == want, name


def test_f383_restraint_mask_too_long_aborts():
    """sander keeps restraintmask in a character(len=256) and appends ';' to
    it (AmberTools 26 src/include/md.h, findmask.F90): a longer mask would be
    cut without a word."""
    from molechestra.s11_mdinputs import MAX_RESTRAINTMASK, restraint_mask

    assert MAX_RESTRAINTMASK == 255
    scattered = list(range(1000, 1000 + 2 * 80, 2))     # 80 separate waters
    with pytest.raises(PreflightError, match="255"):
        restraint_mask("Na+", "Cl-", scattered)
    # contiguous waters compress to one range, however many there are
    assert len(restraint_mask("Na+", "Cl-", range(306, 906))) < 40


def _restrained_by_openmm_script(script: str, n_atoms: int) -> list[int]:
    """Runs the selection of the generated run_md.py without OpenMM: only its
    constants and `restrained_indices` are executed."""
    tree = ast.parse(script)
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "RESTRAINED_RANGES"
                for t in n.targets))
            or (isinstance(n, ast.FunctionDef)
                and n.name == "restrained_indices")]
    assert len(keep) == 2, "run_md.py lost RESTRAINED_RANGES/restrained_indices"
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "run_md", "exec"), ns)
    return ns["restrained_indices"](n_atoms)


def test_f383_openmm_restrains_same_atoms_as_amber(tmp_path):
    from molechestra import export
    from molechestra.s11_mdinputs import restrained_atoms

    prmtop, inpcrd, _cpx = _work(tmp_path)
    p = export._protocol(_ctx(tmp_path))
    p.update(salt_cation="Na+", salt_anion="Cl-", crystal_water_residues=[5])
    out = tmp_path / "omm"
    out.mkdir()
    export._openmm(out, prmtop, inpcrd, p)
    script = (out / "run_md.py").read_text(encoding="utf-8")
    got = _restrained_by_openmm_script(script, 18)
    assert got == restrained_atoms(prmtop, "Na+", "Cl-", [5])
    assert got == [0, 1, 2, 3, 4, 5, 6, 9]
    assert compile(script, "run_md.py", "exec")


def test_f384_gromacs_export_says_crystal_waters_are_not_restrained(caplog):
    """GROMACS restrains per moleculetype, and the crystal waters share the
    WAT moleculetype with the box: the export cannot hold only their O, so it
    has to say so instead of exporting a protocol that differs in silence."""
    import logging

    from molechestra import export

    with caplog.at_level(logging.WARNING, logger="molechestra"):
        export._warn_gromacs_crystal_waters({"crystal_water_residues": [5]})
    assert "crystal" in caplog.text and "NOT restrained" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        export._warn_gromacs_crystal_waters({"crystal_water_residues": []})
    assert caplog.text == ""


def test_f383_methods_text_says_the_crystal_water_oxygens_were_restrained(
        tmp_path):
    from molechestra.methods import Data, _text
    from molechestra.s11_mdinputs import md_inputs

    _work(tmp_path)
    ctx = _ctx(tmp_path)
    md_inputs(ctx)
    for lang, words in (("en", "oxygen atoms of the 1 conserved"),
                        ("es", "oxigeno de las 1 aguas")):
        paragraphs, _ = _text(Data(tmp_path, ctx.state.data, lang), lang)
        assert words in " ".join(paragraphs), lang
    # without crystal waters the sentence is not there
    other = tmp_path / "none"
    other.mkdir()
    _work(other, n_xtal=0)
    ctx = _ctx(other)
    md_inputs(ctx)
    paragraphs, _ = _text(Data(other, ctx.state.data, "en"), "en")
    assert "crystallographic waters were restrained" not in " ".join(
        paragraphs)


def test_f383_methods_text_follows_the_eq_weights(tmp_path):
    """Revision: '--eq-stages' can end in a weight > 0; the sentence must not
    claim the crystal water O were released in the last stage."""
    from molechestra.methods import Data, _text
    from molechestra.s11_mdinputs import md_inputs

    _work(tmp_path)
    ctx = _ctx(tmp_path, eq_stages="5,2,1")
    md_inputs(ctx)
    text = " ".join(_text(Data(tmp_path, ctx.state.data, "en"), "en")[0])
    assert "oxygen atoms of the 1 conserved" in text
    assert "except in its last stage" not in text
    assert "with weight > 0" in text


def test_f383_cache_is_redone_when_complex_pdb_changes(tmp_path):
    """Revision: the cached residues are tied to the prmtop AND complex.pdb."""
    import json

    from molechestra import xtal_waters

    prmtop, inpcrd, cpx = _work(tmp_path)
    ctx = _ctx(tmp_path)
    assert xtal_waters.ensure(ctx, prmtop, inpcrd) == [5]
    data = json.loads(ctx.paths.crystal_waters_json.read_text())
    data["residues"] = [6]                       # a stale list
    ctx.paths.crystal_waters_json.write_text(json.dumps(data))
    assert xtal_waters.ensure(ctx, prmtop, inpcrd) == [6]   # same inputs
    cpx.write_text(cpx.read_text().replace("REMARK", "REMARK") + "\n")
    assert xtal_waters.ensure(ctx, prmtop, inpcrd) == [5]   # re-measured


def test_f383_export_measures_crystal_waters_on_the_exported_prmtop(
        tmp_path, monkeypatch):
    """Revision: export takes the crystal waters from the prmtop it exports
    (xtal_waters.ensure), not from what md-inputs recorded earlier."""
    import json

    from molechestra import export

    _work(tmp_path)
    (tmp_path / "state.json").write_text(json.dumps(
        {"version": 1, "stages": {"md-inputs": {"extra": {
            "salt_cation": "Na+", "salt_anion": "Cl-",
            "crystal_water_residues": [6], "eq_stages": [5.0, 0.0]}}}}))
    seen = {}
    monkeypatch.setattr(export, "_openmm",
                        lambda out, pt, crd, p: seen.update(p) or [])
    export.export(_ctx(tmp_path, format="openmm", export_dir=None,
                       prmtop=None, inpcrd=None))
    assert seen["crystal_water_residues"] == [5]
