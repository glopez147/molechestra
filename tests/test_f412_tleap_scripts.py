"""F412: the tleap scripts, as pure functions.

They were f-strings inside `tleap()`, which has to resolve the force field,
count waters and run tleap twice. The only way to check what the script said
was to read the SOURCE of the function with `inspect.getsource` (three tests in
the suite did exactly that) or to have AmberTools and run it.

A source-inspection test passes with a string that is never generated, and
fails on a reformatting that changes nothing. These ones look at what really
comes out.
"""
from __future__ import annotations

import pytest

from molechestra.s09_tleap import script_pass1, script_pass2

ARGS = dict(header="source leaprc.protein.ff14SB\n", pdb_tleap="complex.pdb",
            bonds="bond mol.1.SG mol.2.SG\n", cation="Na+", anion="Cl-",
            solvate_cmd="solvateoct", water_box="TIP3PBOX", buffer=10.0)


def _p1(**over) -> str:
    return script_pass1(**{**ARGS, "ions_p1": "ions_p1.pdb",
                           "solv_p1": "solv_p1.pdb", **over})


def _p2(**over) -> str:
    return script_pass2(**{**ARGS, "addsalt": "", "solv_pdb": "solv.pdb",
                           "prmtop": "SYS.prmtop", "inpcrd": "SYS.inpcrd",
                           **over})


def test_f412_pass_1_counts_waters_and_writes_no_topology():
    s = _p1()
    assert s.startswith(ARGS["header"])
    assert "mol = loadpdb complex.pdb\n" in s
    assert "bond mol.1.SG mol.2.SG\n" in s
    assert "solvateoct mol TIP3PBOX 10.0\n" in s
    assert s.endswith("quit\n")
    # pass 1 only measures: a topology here would be the one WITHOUT salt
    assert "saveamberparm" not in s


def test_f111_pass_1_saves_in_unit_order():
    """savepdb puts the solvent at the end by default: with crystallographic
    waters and counterions, the index read from solv_p1.pdb was not tleap's
    mol.N and 'remove' deleted the counterions (F111 review, 1CRN with 3
    crystal WAT and addions Na+ 2, the GPU station). `reorder_residues off`
    (AmberTools 26, unitio.c) saves in the order of the unit."""
    s = _p1()
    assert s.index("set default reorder_residues off") < s.index("savepdb")
    # and pass 2 does NOT carry it: it was for READING the indices
    assert "reorder_residues" not in _p2()


def test_f206_pass_1_saves_the_copy_right_after_addions():
    """The offset is not guessed: it is measured by saving the system RIGHT
    after addions (before solvating) and subtracting its waters from those of
    the complex."""
    s = _p1()
    # after the SECOND addions: between the two, the anion's replacements
    # would be missing
    assert s.rindex("addions") < s.index("ions_p1.pdb") < s.index("solvateoct")
    assert s.index("reorder_residues off") < s.index("ions_p1.pdb")


def test_f412_pass_2_repeats_pass_1_and_adds_the_salt():
    """Pass 2 has to be the SAME system (it is deterministic) plus the salt:
    if the solvation differed, the indices chosen on solv_p1 would point at
    other waters."""
    p1, p2 = _p1(), _p2(addsalt="addIons mol Na+ 1\n")
    for line in ("mol = loadpdb complex.pdb\n", "bond mol.1.SG mol.2.SG\n",
                 "check mol\n", "addions mol Na+ 0\n", "addions mol Cl- 0\n",
                 "solvateoct mol TIP3PBOX 10.0\n"):
        assert line in p1 and line in p2, line
    assert "addIons mol Na+ 1\n" in p2
    # the salt goes AFTER solvating (its waters are those of the box) and
    # BEFORE saving
    assert (p2.index("solvateoct") < p2.index("addIons mol Na+ 1")
            < p2.index("saveamberparm"))
    assert "saveamberparm mol SYS.prmtop SYS.inpcrd\n" in p2


def test_f412_without_salt_pass_2_is_pass_1_plus_the_topology():
    """--salt-mM 0: no `addIons` of its own, and the system is the same."""
    p2 = _p2(addsalt="")
    assert "addIons" not in p2
    assert p2.count("addions mol ") == 2          # only the neutralisation


@pytest.mark.parametrize("cmd", ["solvateoct", "solvatebox"])
def test_f412_the_box_shape_is_the_one_asked_for(cmd):
    assert f"{cmd} mol TIP3PBOX 10.0\n" in _p1(solvate_cmd=cmd)
    assert f"{cmd} mol TIP3PBOX 10.0\n" in _p2(solvate_cmd=cmd)


def test_f412_they_are_pure():
    """Same arguments, same script, and nothing written to disk: that is what
    makes them testable without AmberTools."""
    assert _p1() == _p1()
    assert _p2() == _p2()
