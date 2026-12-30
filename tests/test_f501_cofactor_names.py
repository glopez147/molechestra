"""F501: the cofactor reached tleap with names its unit does not know.

Measured on the lab server (2026-12-06) preparing 1RA2 (E. coli DHFR, NADP+ + folate)
with `--cofactor nadp-ryde`: that package of the library has NO atom map, so
`assemble` assumed the identity and wrote the crystal's names (O5B, C5B, C1D,
O1N...) as if they were those of the Ryde unit NPD (C'A1, OPN1...). Nothing
checked it; the run died in the SECOND tleap pass, after the docking and after
7 minutes of RESP, with 25 lines of 'Atom .R<NPD 160>.A<O5B 76> does not have
a type' and no instruction.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from molechestra.errors import PreflightError
from molechestra.s08_assemble import check_cofactor_names, unit_atom_names

PREP = """\
  0  0  2

NADP+, Total charge -3; U. Ryde
npd.dat
 NPD  INT     1
 CORR OMIT DU   BEG
   0.00000
   1  DUMM  DU    M    0  -1  -2      .000      .000      .000    .00000
   2  DUMM  DU    M    1   0  -1     1.000      .000      .000    .00000
   3  DUMM  DU    M    2   1   0     1.000    90.000      .000    .00000
   4  C6N   CA    M    3   2   1     1.000    80.257   304.544    .05510
   5  H6N   H4    E    4   3   2     1.094    87.423   114.196    .20620
   6  C'N1  CT    M    4   3   2     1.403    39.816   260.797   -.26410

DONE

NADP+ with the 2'-phosphate protonated
np2.dat
 NP2  INT     1
 CORR OMIT DU   BEG
   0.00000
   1  DUMM  DU    M    0  -1  -2      .000      .000      .000    .00000
   4  OTHER CT    M    3   2   1     1.000    80.257   304.544    .05510

DONE
STOP
"""

LIB = """\
!!index array str
 "NPD"
!entry.NPD.unit.atoms table  str name  str type  int typex  int resx
 "C6N" "CA" 0 1 131072 1 6 0.0551
 "H6N" "H4" 0 1 131073 2 1 0.2062
!entry.NPD.unit.atomspertinfo table  str pname  str ptype
 "C6N" "CA" 0 -1 0.0
"""


def test_f501_the_atom_names_of_a_prep_unit_are_read(tmp_path):
    p = tmp_path / "nadp.prep"
    p.write_text(PREP, encoding="utf-8")
    assert unit_atom_names(p, "NPD") == ["C6N", "H6N", "C'N1"]
    # the second unit of the same file is another unit, not more atoms of NPD
    assert unit_atom_names(p, "NP2") == ["OTHER"]


def test_f501_the_atom_names_of_a_lib_unit_are_read(tmp_path):
    p = tmp_path / "nadp.lib"
    p.write_text(LIB, encoding="utf-8")
    assert unit_atom_names(p, "NPD") == ["C6N", "H6N"]


def test_f501_a_name_the_unit_does_not_know_aborts_with_the_flag(tmp_path):
    p = tmp_path / "nadp.prep"
    p.write_text(PREP, encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        check_cofactor_names(["C6N", "C'N1", "O5B", "C1D"], prep=p,
                             unit="NPD", chain="A")
    msg = str(e.value)
    assert "O5B" in msg and "C1D" in msg and "NPD" in msg
    # it has to say what to do, not only that it failed
    assert "--cofactor-map" in msg


def test_f501_names_that_do_match_say_nothing(tmp_path):
    p = tmp_path / "nadp.prep"
    p.write_text(PREP, encoding="utf-8")
    # the two HEAVY atoms of the unit, which is what the cofactor block
    # carries (tleap rebuilds the hydrogens)
    assert check_cofactor_names(["C6N", "C'N1"], prep=p, unit="NPD",
                                chain="A") is None


def test_f501_without_a_readable_unit_it_does_not_invent_an_error(tmp_path):
    """A file that cannot be parsed is not evidence that the names are wrong:
    the check stays quiet and tleap goes on being the one that decides."""
    p = tmp_path / "weird.prep"
    p.write_text("nothing useful here\n", encoding="utf-8")
    assert check_cofactor_names(["X1"], prep=p, unit="NPD", chain="A") is None
    assert check_cofactor_names(["X1"], prep=tmp_path / "missing.prep",
                                unit="NPD", chain="A") is None


def test_f501_the_real_case_of_1ra2_the_published_nadp_package(tmp_path):
    """The package that was run: the names of the crystal's NAP are NOT those
    of the Ryde unit NPD. The .prep is the one that ships with molechestra."""
    prep = (Path(__file__).resolve().parents[1] / "molechestra" / "cofactors"
            / "published" / "nad-ryde" / "nadp+.prep")
    names = unit_atom_names(prep, "NPD")
    assert "C4N" in names          # the nicotinamide does match
    assert "O5B" not in names      # the riboses and the phosphates do not
    with pytest.raises(PreflightError) as e:
        check_cofactor_names(["C4N", "O5B"], prep=prep, unit="NPD", chain="A")
    assert "O5B" in str(e.value)


# --------------------------------------------------------------------------- #
# F503: what the scientific review of 2026-12-06 found in the guard itself     #
# --------------------------------------------------------------------------- #
PREP_TOPO4 = """\
  0  0  2

a unit whose atoms use the topological type '4'
x.dat
 XXX  INT     1
 CORR OMIT DU   BEG
   0.00000
   1  DUMM  DU    M    0  -1  -2      .000      .000      .000    .00000
   4  C1    CT    M    3   2   1     1.000    80.000   300.000    .05000
   5  C2    CT    4    4   3   2     1.500   109.500   180.000    .05000
   6  C3    CT    S    5   4   3     1.500   109.500   180.000    .05000

DONE
STOP
"""


def test_f503_an_atom_with_the_topological_type_4_is_not_the_end_of_the_unit():
    """The .prep column admits 4 as well, and a line that was not recognised
    used to be read as 'the unit is over': the list came back TRUNCATED and
    the guard then aborted a legitimate run blaming the names."""
    import tempfile

    p = Path(tempfile.mkdtemp()) / "x.prep"
    p.write_text(PREP_TOPO4, encoding="utf-8")
    assert unit_atom_names(p, "XXX") == ["C1", "C2", "C3"]
    assert check_cofactor_names(["C1", "C2", "C3"], prep=p, unit="XXX",
                                chain="A") is None


def test_f503_a_prep_that_cannot_be_parsed_returns_nothing_not_half(tmp_path):
    """If a line in the middle of the atoms is not understood, the honest
    answer is 'I could not read it' (-> the guard keeps quiet), never a
    partial list that makes the guard abort with a wrong reason."""
    p = tmp_path / "x.prep"
    p.write_text(PREP_TOPO4.replace(
        "   6  C3    CT    S    5   4   3     1.500   109.500   180.000"
        "    .05000",
        "   6  C3    CT    ?    5   4   3  what is this"), encoding="utf-8")
    assert unit_atom_names(p, "XXX") == []
    assert check_cofactor_names(["C1", "C2", "C3"], prep=p, unit="XXX",
                                chain="A") is None


def test_f503_a_map_that_covers_only_part_of_the_unit_also_aborts(tmp_path):
    """The other direction, which was not checked: `nad.map` (44 atoms) on
    the NPD unit (48) wrote a NADP+ WITHOUT its 2'-phosphate. tleap does not
    die there: it builds the four missing atoms with the internal geometry of
    the .prep, and the system comes out with the right NATOM and the right
    charge (scientific review of 2026-12-06)."""
    prep = (Path(__file__).resolve().parents[1] / "molechestra" / "cofactors"
            / "published" / "nad-ryde" / "nadp+.prep")
    from molechestra.s08_assemble import _parse_map
    short = [a for a, _ in _parse_map(Path(__file__).resolve().parents[1]
                                      / "molechestra" / "cofactors" / "nad.map")]
    with pytest.raises(PreflightError) as e:
        check_cofactor_names(short, prep=prep, unit="NPD", chain="A")
    msg = str(e.value)
    assert "P'A2" in msg          # it names the atoms that would be invented
    assert "4 heavy atom(s)" in msg and "48 of them heavy" in msg


def test_f503_hydrogens_of_the_crystal_are_named_as_such(tmp_path):
    """A cofactor that arrives with hydrogens is not a map problem, and
    telling the user to write a map would send them the wrong way."""
    p = tmp_path / "nadp.prep"
    p.write_text(PREP, encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        check_cofactor_names(["C6N", "C'N1", "HB1", "HB2"], prep=p,
                             unit="NPD", chain="A")
    assert "hydrogen" in str(e.value).lower()
