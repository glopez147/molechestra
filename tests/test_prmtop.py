"""Single prmtop reader (molechestra/prmtop.py)."""

import os

from molechestra import prmtop, resp
from molechestra.s11_mdinputs import solute_atoms

PRMTOP = """%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
default_name
%FLAG POINTERS
%FORMAT(10I8)
       6       3       0       0       0       0       0       0       0       0
%FLAG CHARGE
%FORMAT(5E16.8)
  1.82223000E+01 -1.82223000E+01  1.82223000E+01 -5.46669000E+01  1.82223000E+01
  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.20100000E+01  3.02400000E+00  1.60000000E+01  1.60000000E+01  1.00800000E+00
  1.00800000E+00
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
NADPLIG WAT
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1       3       4
"""


def _f(tmp_path, text=PRMTOP):
    f = tmp_path / "x.prmtop"
    f.write_text(text, encoding="utf-8")
    return f


def test_reads_the_sections(tmp_path):
    f = _f(tmp_path)
    assert prmtop.natom(f) == 6
    assert prmtop.masses(f)[1] == 3.024
    assert round(prmtop.net_charge(f), 6) == -1.0
    assert prmtop.residue_pointers(f) == [1, 3, 4]


def test_four_letter_resname_does_not_stick_to_the_next(tmp_path):
    """20a4: 'NADPLIG ' is TWO labels. With split() it came out as 'NADPLIG'
    and solute_atoms returned None because of the misalignment with the
    pointers."""
    f = _f(tmp_path)
    assert prmtop.residue_labels(f) == ["NADP", "LIG", "WAT"]
    assert solute_atoms(f) == 3


def test_rereads_if_the_file_changes(tmp_path):
    f = _f(tmp_path)
    assert prmtop.natom(f) == 6
    f.write_text(PRMTOP.replace("       6       3", "       7       3"),
                 encoding="utf-8")
    st = f.stat()
    os.utime(f, (st.st_atime, st.st_mtime + 5))
    assert prmtop.natom(f) == 7


def test_psi4_python_does_not_inherit_amber_pythonpath(monkeypatch):
    """Activating the molechestra env exports PYTHONPATH to the Python 3.12
    site-packages; inherited by the molechestra-qm Python, Psi4 does not load (seen
    on the GPU station, RTX 5080, on 2026-09-28)."""
    monkeypatch.setenv("PYTHONPATH", "/env/molechestra/lib/python3.12/site-packages")
    env = resp.qm_environment()
    assert "python3.12" not in env["PYTHONPATH"]
    assert env["PYTHONNOUSERSITE"] == "1"


# F112: a truncated prmtop passed as neutral (net charge returned 0.0 without
# the CHARGE section) and validate went on with counts from an incomplete file.
def test_net_charge_of_prmtop_without_charge_aborts_instead_of_zero(tmp_path):
    import pytest

    from molechestra.errors import StageError
    short = PRMTOP.split("%FLAG CHARGE")[0]
    with pytest.raises(StageError, match="truncated"):
        prmtop.net_charge(_f(tmp_path, short))


def test_verify_detects_incomplete_sections(tmp_path):
    import pytest

    from molechestra.errors import StageError
    prmtop.verify(_f(tmp_path))                      # the complete one passes
    without_last = PRMTOP.replace("  0.00000000E+00\n%FLAG MASS", "%FLAG MASS")
    with pytest.raises(StageError, match="CHARGE.*5.*6"):
        prmtop.verify(_f(tmp_path, without_last))
    without_residues = PRMTOP.split("%FLAG RESIDUE_LABEL")[0]
    with pytest.raises(StageError, match="RESIDUE_LABEL"):
        prmtop.verify(_f(tmp_path, without_residues))


def test_validate_aborts_on_truncated_prmtop_naming_it(tmp_path):
    """The 2026-10-17 battery cut SYS.prmtop to 20 kB: validate reported
    charge 0.0000 and NATOM 10611 and aborted only because the ligand was
    missing."""
    from argparse import Namespace
    from types import SimpleNamespace

    import pytest

    from molechestra.errors import StageError
    from molechestra.s10_validate import validate
    top = _f(tmp_path, PRMTOP.split("%FLAG CHARGE")[0])
    crd = tmp_path / "x.inpcrd"
    crd.write_text("default_name\n     6\n")
    ctx = SimpleNamespace(args=Namespace(prmtop=str(top), inpcrd=str(crd)),
                          paths=SimpleNamespace())
    with pytest.raises(StageError, match="x.prmtop.*truncated"):
        validate(ctx)


def test_h_bond_outside_bonds_inc_hydrogen_is_detected(tmp_path):
    """F121: the haem with its H types renamed to 'j7'/'j8' left its 30 C-H in
    BONDS_WITHOUT_HYDROGEN (no SHAKE). prmtop indices = 3*(i-1)."""
    extra = """%FLAG ATOM_NAME
%FORMAT(20a4)
C1  H1  O1  O   H1  H2
%FLAG ATOMIC_NUMBER
%FORMAT(10I8)
       6       1       8       8       1       1
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       9      12       1      9      15       1
%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)
       0       3       2       0       6       3
"""
    f = _f(tmp_path, PRMTOP + extra)
    assert prmtop.h_bonds_without_shake(f) == ["NADP1@C1-NADP1@H1"]
    healthy = extra.replace("       0       3       2       0       6       3",
                         "       0       6       3")
    assert prmtop.h_bonds_without_shake(_f(tmp_path, PRMTOP + healthy)) == []
    assert prmtop.h_bonds_without_shake(_f(tmp_path)) is None


# F180: ZAFF's WT1 (water on the Zn) came in with TIP3P's H1-H2 bond. pmemd
# only recognises as rigid water (SETTLE, "triangulated 3-point waters") the
# residues named like watnam (WAT) with atoms O/H1/H2 (shake.F90, shake_setup);
# the rest go to pmemd.cuda's SHAKEH, which aborts if an H has two bonds
# (cuda/gpu.cpp): rc=255 in the heat of s_1CA2_zn_zaff.
_TWO_WATERS = """%FLAG POINTERS
%FORMAT(10I8)
       6       3       0       0       0       2       0       0       0       0
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.60000000E+01  1.00800000E+00  1.60000000E+01  1.00800000E+00
  1.00800000E+00
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  O   H2  O   H1  H2
%FLAG ATOMIC_NUMBER
%FORMAT(10I8)
       1       8       1       8       1       1
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
WT1 WAT
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1       4
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1       3       6       1       0       6       2       9
      12       1       9      15       1      12      15       2
%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)

"""


def test_h_with_two_bonds_outside_fast_water_is_detected_f180(tmp_path):
    f = _f(tmp_path, "%VERSION  VERSION_STAMP = V0001.000\n" + _TWO_WATERS)
    # the WAT (pmemd's fast water) has the same H1-H2 and does not count
    assert prmtop.multibonded_hydrogens(f) == [
        "WT11@H1 (WT11@O, WT11@H2)", "WT11@H2 (WT11@O, WT11@H1)"]
    without_hh = _TWO_WATERS.replace(
        "       0       3       1       3       6       1       0       6       2"
        "       9\n      12       1       9      15       1      12      15       2",
        "       0       3       1       3       6       1       9      12       1"
        "       9\n      15       1      12      15       2")
    assert without_hh != _TWO_WATERS
    f2 = _f(tmp_path, "%VERSION  VERSION_STAMP = V0001.000\n" + without_hh)
    assert prmtop.multibonded_hydrogens(f2) == []


def test_without_atomic_number_cannot_decide_f180(tmp_path):
    assert prmtop.multibonded_hydrogens(_f(tmp_path)) is None


def test_validate_aborts_on_h_with_two_bonds_and_says_what_to_do_f180(
        tmp_path, monkeypatch):
    """validate let the WT1 with H1-H2 through: the error only showed up in the
    pmemd.cuda heat, after the three minimisations (rc=255)."""
    import json
    from argparse import Namespace
    from types import SimpleNamespace

    import pytest

    from molechestra import s10_validate as v
    from molechestra.errors import ValidationError
    top = _f(tmp_path, "%VERSION  VERSION_STAMP = V0001.000\n" + _TWO_WATERS)
    crd = tmp_path / "x.inpcrd"
    crd.write_text("default_name\n     6\n")
    for name, value in (("_net_charge", 0.0), ("_natom_inpcrd", 6),
                          ("_box_from_inpcrd", None), ("_labels", {}),
                          ("_stretched_bonds", []), ("_protein_geometry", {}),
                          ("_missing_declared_bonds", []),
                          ("_expected_cofactor_copies", None)):
        monkeypatch.setattr(v, name, lambda *a, _v=value, **k: _v)
    monkeypatch.setattr(v, "check_hmr", lambda *a, **k: (False, 0, 0.0))
    monkeypatch.setattr(v.prmtop_io, "h_bonds_without_shake", lambda *a: [])
    vj = tmp_path / "validation.json"
    ctx = SimpleNamespace(
        args=Namespace(prmtop=str(top), inpcrd=str(crd), resname="WT1",
                       salt_mM=None),
        paths=SimpleNamespace(complex_pdb=tmp_path / "no.pdb",
                              validation_json=vj,
                              crystal_waters_json=tmp_path / "cw.json"),
        state=SimpleNamespace(data={}))
    with pytest.raises(ValidationError, match="WT11@H1.*SHAKEH.*LOOP"):
        try:
            v.validate(ctx)
        except ValidationError as e:
            raise ValidationError(str(e).replace("\n", " ")) from None
    assert len(json.loads(vj.read_text())["h_multiple_bonds"]) == 2


# F180, SHAKEH's other exit: pmemd.cuda builds each group from the heavier
# atom of the first bond and adds the other BONDS_INC_HYDROGEN bonds touching
# it; with ntc=2 (no TI) it stops with "Too many hydrogens for a hydrogen
# network, exiting." when the extras counter reaches 4, i.e. with 5 H on the
# same heavy atom (pmemd26 cuda/gpu.cpp, gpu_shake_setup_, l. 5784-5790). WAT
# waters with O/H1/H2 go through SETTLE and do not count.
def _heavy_with_h(n_h: int) -> str:
    natom = 1 + n_h
    masses = ["  1.20100000E+01"] + ["  1.00800000E+00"] * n_h
    names = ["C"] + [f"H{k}" for k in range(1, n_h + 1)]
    bonds = []
    for k in range(1, n_h + 1):
        bonds += [0, 3 * k, 1]
    def rows(vals, fmt, per):
        return "\n".join("".join(fmt(x) for x in vals[i:i + per])
                         for i in range(0, len(vals), per))
    return (
        "%VERSION  VERSION_STAMP = V0001.000\n"
        "%FLAG POINTERS\n%FORMAT(10I8)\n"
        f"{natom:8d}       2       0       0       0       1       0       0"
        "       0       0\n"
        "%FLAG CHARGE\n%FORMAT(5E16.8)\n"
        + rows(["  0.00000000E+00"] * natom, str, 5) + "\n"
        "%FLAG MASS\n%FORMAT(5E16.8)\n" + rows(masses, str, 5) + "\n"
        "%FLAG ATOM_NAME\n%FORMAT(20a4)\n"
        + rows(names, lambda s: f"{s:<4}", 20) + "\n"
        "%FLAG ATOMIC_NUMBER\n%FORMAT(10I8)\n"
        + rows([6] + [1] * n_h, lambda x: f"{x:8d}", 10) + "\n"
        "%FLAG RESIDUE_LABEL\n%FORMAT(20a4)\nLIG\n"
        "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n       1\n"
        "%FLAG BONDS_INC_HYDROGEN\n%FORMAT(10I8)\n"
        + rows(bonds, lambda x: f"{x:8d}", 10) + "\n"
        "%FLAG BONDS_WITHOUT_HYDROGEN\n%FORMAT(10I8)\n\n")


def test_f180_heavy_atom_with_too_many_h_for_shakeh(tmp_path):
    five = _f(tmp_path, _heavy_with_h(5))
    assert prmtop.heavy_with_too_many_h(five) == [
        "LIG1@C (5 H: LIG1@H1, LIG1@H2, LIG1@H3, LIG1@H4, LIG1@H5)"]
    # four (an NH4+, a CH4) is the maximum pmemd.cuda accepts
    assert prmtop.heavy_with_too_many_h(_f(tmp_path, _heavy_with_h(4))) == []
    # the fast-water WAT does not count, and without ATOMIC_NUMBER it is undecided
    water = _f(tmp_path, "%VERSION  VERSION_STAMP = V0001.000\n" + _TWO_WATERS)
    assert prmtop.heavy_with_too_many_h(water) == []
    assert prmtop.heavy_with_too_many_h(_f(tmp_path)) is None


def test_validate_aborts_on_heavy_atom_with_five_h_and_says_what_to_do_f180(
        tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    from types import SimpleNamespace

    import pytest

    from molechestra import s10_validate as v
    from molechestra.errors import ValidationError
    top = _f(tmp_path, _heavy_with_h(5))
    crd = tmp_path / "x.inpcrd"
    crd.write_text("default_name\n     6\n")
    for name, value in (("_net_charge", 0.0), ("_natom_inpcrd", 6),
                          ("_box_from_inpcrd", None), ("_labels", {}),
                          ("_stretched_bonds", []), ("_protein_geometry", {}),
                          ("_missing_declared_bonds", []),
                          ("_expected_cofactor_copies", None)):
        monkeypatch.setattr(v, name, lambda *a, _v=value, **k: _v)
    monkeypatch.setattr(v, "check_hmr", lambda *a, **k: (False, 0, 0.0))
    monkeypatch.setattr(v.prmtop_io, "h_bonds_without_shake", lambda *a: [])
    vj = tmp_path / "validation.json"
    ctx = SimpleNamespace(
        args=Namespace(prmtop=str(top), inpcrd=str(crd), resname="LIG",
                       salt_mM=None),
        paths=SimpleNamespace(complex_pdb=tmp_path / "no.pdb",
                              validation_json=vj,
                              crystal_waters_json=tmp_path / "cw.json"),
        state=SimpleNamespace(data={}))
    with pytest.raises(ValidationError,
                       match="BONDS_INC_HYDROGEN.*LIG1@C.*Too many hydrogens"):
        try:
            v.validate(ctx)
        except ValidationError as e:
            raise ValidationError(str(e).replace("\n", " ")) from None
    assert len(json.loads(vj.read_text())["h_too_many_per_heavy"]) == 1
