"""F672: the solute-image separation `validate` writes (and `methods`
publishes) must be measured on the system that is simulated.

Before: `_periodic_image` measured complex.pdb, the solute BEFORE tleap
(soluble: solvateoct rotates it) or packmol-memgen (membrane: oriented) moved
it, with a fixed 9 A cutoff while a membrane MD runs with 10 A, and the
warning said "Raise --buffer", which does nothing to a bilayer. Measured on
the GPU station (RTX 5080, 2026-12-11, 7 real work dirs): the solute of the inpcrd is rotated
63-171 deg with respect to complex.pdb (Kabsch fit RMSD <= 0.0006 A) and the
gap recorded in validation.json was off by 2-17 A, in both directions
(5G6R_holo 9.02 -> 25.86 A, f568/tpl membrane 52.36 -> 39.34 A).

Pure Python + numpy: AmberTools is not needed.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

#: Z of the elements the fixtures use
_Z = {"C": 6, "N": 7, "O": 8, "H": 1, "P": 15, "Na": 11}


def _write_prmtop(path: Path, residues) -> None:
    """residues: [(resname, [(atom name, element), ...]), ...]"""
    names, elems, labels, pointers = [], [], [], []
    for resname, atoms in residues:
        pointers.append(len(names) + 1)
        labels.append(resname)
        names += [n for n, _e in atoms]
        elems += [e for _n, e in atoms]
    natom = len(names)
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG POINTERS", "%FORMAT(10I8)",
             f"{natom:8d}" + "       0" * 10 + f"{len(labels):8d}",
             "%FLAG ATOM_NAME", "%FORMAT(20a4)"]
    for i in range(0, natom, 20):
        lines.append("".join(f"{n:<4}" for n in names[i:i + 20]))
    lines += ["%FLAG ATOMIC_NUMBER", "%FORMAT(10I8)"]
    for i in range(0, natom, 10):
        lines.append("".join(f"{_Z[e]:8d}" for e in elems[i:i + 10]))
    lines += ["%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    for i in range(0, len(labels), 20):
        lines.append("".join(f"{r:<4}" for r in labels[i:i + 20]))
    lines += ["%FLAG RESIDUE_POINTER", "%FORMAT(10I8)"]
    for i in range(0, len(pointers), 10):
        lines.append("".join(f"{x:8d}" for x in pointers[i:i + 10]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_inpcrd(path: Path, xyz, box=None) -> None:
    vals = [v for p in xyz for v in p]
    lines = ["T", f"{len(xyz):6d}"]
    for i in range(0, len(vals), 6):
        lines.append("".join(f"{v:12.7f}" for v in vals[i:i + 6]))
    if box:
        lines.append("".join(f"{v:12.7f}" for v in box))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


#: an orthorhombic box; in the inpcrd the solute lies along z, 30.5 A long:
#: its closest image is along z at 40 - 30.5 = 9.5 A (above the 9 A of a
#: soluble MD, below the 10 A of a membrane one). In complex.pdb the SAME
#: solute lay along x, where it would have measured 60 - 30.5 = 29.5 A.
_BOX = [60.0, 60.0, 40.0, 90.0, 90.0, 90.0]


def _system(tmp_path, *, lipids=False, box=_BOX):
    res = [("ALA", [("CA", "C"), ("HA", "H")]),
           ("ALA", [("CA", "C"), ("HA", "H")]),
           ("Na+", [("Na+", "Na")]),
           ("WAT", [("O", "O"), ("H1", "H"), ("H2", "H")])]
    xyz = [(30.0, 30.0, 4.75), (30.0, 31.0, 4.75),       # heavy at z 4.75
           (30.0, 30.0, 35.25), (30.0, 31.0, 35.25),     # heavy at z 35.25
           # salt and water: they span the whole box and are NOT solute
           (1.0, 1.0, 1.0), (59.0, 59.0, 39.0), (59.5, 59.0, 39.0),
           (59.0, 59.5, 39.0)]
    if lipids:
        # a Lipid21 POPC is three residues (PC + PA + OL); spread across the
        # box, they are NOT solute either
        res += [("PC", [("P31", "P")]), ("PA", [("C12", "C")]),
                ("OL", [("C112", "C")])]
        xyz += [(0.5, 0.5, 0.5), (59.5, 0.5, 20.0), (0.5, 59.5, 39.5)]
    _write_prmtop(tmp_path / "SYS.prmtop", res)
    _write_inpcrd(tmp_path / "SYS.inpcrd", xyz, box)
    # complex.pdb: the solute along x (what assemble wrote, before tleap
    # rotated it). The fixed code must NOT read it.
    (tmp_path / "complex.pdb").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00"
        "           C\n"
        "ATOM      2  CA  ALA A   2      30.500   0.000   0.000  1.00  0.00"
        "           C\nEND\n", encoding="utf-8")
    return tmp_path / "SYS.prmtop", tmp_path / "SYS.inpcrd"


def test_f672_gap_is_measured_on_the_inpcrd_not_on_complex_pdb(tmp_path):
    from molechestra.s10_validate import _periodic_image

    prmtop, inpcrd = _system(tmp_path)
    image = _periodic_image(prmtop, inpcrd, membrane=False)
    assert image["min_image_gap"] == pytest.approx(9.5, abs=0.01)
    assert image["closest_image"] in ([0, 0, 1], [0, 0, -1])
    assert image["measured_on"] == "inpcrd"


def test_f672_soluble_uses_the_md_cutoff_and_buffer_advice(tmp_path, caplog):
    from molechestra.s10_validate import _periodic_image
    from molechestra.s11_mdinputs import DEFAULT_CUT

    prmtop, inpcrd = _system(tmp_path, box=[60.0, 60.0, 38.0, 90, 90, 90])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        image = _periodic_image(prmtop, inpcrd, membrane=False)
    assert image["cutoff"] == DEFAULT_CUT
    assert image["min_image_gap"] == pytest.approx(7.5, abs=0.01)
    assert image["ok"] is False
    assert "--buffer" in caplog.text
    assert "--membrane-dist" not in caplog.text


def test_f672_membrane_uses_the_md_cutoff_and_names_membrane_levers(
        tmp_path, caplog):
    from molechestra.s10_validate import _periodic_image
    from molechestra.s11_mdinputs import MEMBRANE_CUT

    prmtop, inpcrd = _system(tmp_path, lipids=True)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        image = _periodic_image(prmtop, inpcrd, membrane=True)
    # 9.5 A: fine against the 9 A of a soluble MD, not against the 10 A the
    # membrane MD runs with
    assert image["cutoff"] == MEMBRANE_CUT == 10.0
    assert image["min_image_gap"] == pytest.approx(9.5, abs=0.01)
    assert image["ok"] is False
    assert "--membrane-dist" in caplog.text
    assert "--membrane-dims" in caplog.text
    assert "--buffer" not in caplog.text


def test_f672_lipids_are_not_solute_in_a_membrane(tmp_path):
    """The lipids span the box (they are periodic by construction); taken as
    solute the gap would be negative."""
    from molechestra.s10_validate import _periodic_image

    prmtop, inpcrd = _system(tmp_path, lipids=True)
    image = _periodic_image(prmtop, inpcrd, membrane=True)
    assert image["min_image_gap"] == pytest.approx(9.5, abs=0.01)


def test_f672_without_a_box_nothing_is_measured_and_the_log_says_why(
        tmp_path, caplog):
    from molechestra.s10_validate import _periodic_image

    prmtop, inpcrd = _system(tmp_path, box=None)
    with caplog.at_level(logging.INFO, logger="molechestra"):
        assert _periodic_image(prmtop, inpcrd, membrane=False) == {}
    assert "no box" in caplog.text


def test_f672_unreadable_coordinates_give_nothing_and_a_warning(
        tmp_path, caplog):
    from molechestra.s10_validate import _periodic_image

    prmtop, inpcrd = _system(tmp_path)
    # an inpcrd of another system (fewer atoms than the prmtop)
    _write_inpcrd(inpcrd, [(0.0, 0.0, 0.0)] * 3, _BOX)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert _periodic_image(prmtop, inpcrd, membrane=False) == {}
    assert "not measured" in caplog.text


# --------------------------------------------------------------------------- #
# methods: only a measurement of the simulated coordinates is published        #
# --------------------------------------------------------------------------- #
def _methods_text(tmp_path, image, lang="en"):
    from test_assembly import _system as assembled

    from molechestra.methods import Data, _text

    assembled(tmp_path)
    val = json.loads((tmp_path / "validation.json").read_text(
        encoding="utf-8"))
    val["periodic_image"] = image
    (tmp_path / "validation.json").write_text(json.dumps(val),
                                              encoding="utf-8")
    state_data = json.loads((tmp_path / "state.json").read_text(
        encoding="utf-8"))
    return " ".join(_text(Data(tmp_path, state_data, lang), lang)[0])


def test_f672_methods_skip_a_gap_measured_on_complex_pdb(tmp_path):
    """A validation.json written before F672 has no 'measured_on': its gap is
    the one of complex.pdb, which is not the simulated system."""
    txt = _methods_text(tmp_path, {"box_shape": "oct", "min_image_gap": 9.02,
                                   "cutoff": 9.0, "ok": True})
    assert "periodic image" not in txt


def test_f672_methods_publish_the_inpcrd_gap_with_its_cutoff(tmp_path):
    image = {"box_shape": "box", "min_image_gap": 39.34, "cutoff": 10.0,
             "ok": True, "measured_on": "inpcrd"}
    (tmp_path / "en").mkdir()
    (tmp_path / "es").mkdir()
    txt = _methods_text(tmp_path / "en", image)
    assert ("minimum distance between the solute and its periodic image in "
            "the starting coordinates is at least 39.34 A") in txt
    assert "10 A non-bonded cutoff" in txt
    es = _methods_text(tmp_path / "es", image, "es")
    assert "separacion minima entre el soluto y su imagen periodica" in es
    assert "es de al menos 39" in es
    assert "corte no enlazante de 10 A" in es


# --------------------------------------------------------------------------- #
# F690: a box-less inpcrd with an even NATOM was read as having a box          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("natom", [4, 5])
def test_f690_a_boxless_inpcrd_has_no_box_whatever_natom(tmp_path, natom):
    from molechestra.s10_validate import _box_from_inpcrd

    f = tmp_path / "x.inpcrd"
    # 4 atoms = 12 numbers = two full lines: the last one has 6 numbers and
    # was returned as the box [6, 7, 8, 9, 10, 11]
    _write_inpcrd(f, [(3.0 * i, 3.0 * i + 1, 3.0 * i + 2)
                      for i in range(natom)])
    assert _box_from_inpcrd(f) is None
    _write_inpcrd(f, [(0.0, 0.0, 0.0)] * natom, _BOX)
    assert _box_from_inpcrd(f) == pytest.approx(_BOX)


@pytest.mark.parametrize("marked,expected", [(True, 39.34), (False, None)])
def test_f672_assembly_table_shows_only_the_inpcrd_gap(tmp_path, marked,
                                                       expected):
    """Scientific review: the assembly table kept showing the complex.pdb gap
    of a validation.json from before F672 (52.36 A on f568/tpl, 39.34 real)
    that methods no longer states."""
    from test_assembly import _system as assembled

    from molechestra.assembly import assembly_table

    state = assembled(tmp_path)
    val = json.loads((tmp_path / "validation.json").read_text(
        encoding="utf-8"))
    val["periodic_image"] = {"box_shape": "box", "min_image_gap": 39.34,
                             "cutoff": 10.0, "ok": True}
    if marked:
        val["periodic_image"]["measured_on"] = "inpcrd"
    (tmp_path / "validation.json").write_text(json.dumps(val),
                                              encoding="utf-8")
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    assert t["sistema"]["separacion_minima_imagen_A"] == expected
