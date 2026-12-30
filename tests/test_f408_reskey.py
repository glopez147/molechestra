"""F408: the identity of a residue was built by hand in 73 places across 13
files (audit of 2026-11-26), in three spellings that are NOT the same key. This
change replaced 43 of them in 10 files; the rest are a different key.

The one that matters is the one that comes from JSON: a residue written with
`icode: null`, with `"52 "` or with `resseq` as a string does not match one
normalised the other way, and nothing says so.
"""
from __future__ import annotations

import pytest

from molechestra.reskey import ResKey


def test_f408_the_three_spellings_give_the_SAME_key():
    """The whole point: an atom, a dict with the code stripped, one with
    `null`, one with blanks and one with the number as a string are the same
    residue."""
    from molechestra.pdbio import Atom

    atom = Atom(record="ATOM", serial=1, name="CA", resname="CYS", chain="A",
                resseq=52, x=0.0, y=0.0, z=0.0, element="C", icode="")
    keys = {
        ResKey.of(atom),
        ResKey.of({"chain": "A", "resseq": 52, "icode": ""}),
        ResKey.of({"chain": "A", "resseq": 52, "icode": None}),
        ResKey.of({"chain": "A", "resseq": 52, "icode": " "}),
        ResKey.of({"chain": "A", "resseq": "52", "icode": ""}),
        ResKey.of({"chain": "A", "resseq": 52}),          # no key at all
        ResKey.of(("A", 52, "")),
        ResKey.of(("A", 52)),
        ResKey.make("A", 52),
    }
    assert keys == {ResKey("A", 52, "")}


def test_f408_an_insertion_code_is_a_different_residue():
    """52 and 52A are two residues: normalising must not merge them."""
    assert ResKey.of({"chain": "A", "resseq": 52, "icode": "A"}) \
        != ResKey.of({"chain": "A", "resseq": 52, "icode": ""})
    assert ResKey.of({"chain": "A", "resseq": 52, "icode": " A "}) \
        == ResKey("A", 52, "A")
    # and neither are two chains, nor two numbers
    assert ResKey.make("A", 52) != ResKey.make("B", 52)
    assert ResKey.make("A", 52) != ResKey.make("A", 53)


def test_f408_it_is_a_tuple_of_three_and_compares_as_one():
    """It replaces tuples built by hand: it has to compare, unpack and index
    like them, or every `k[2]` of the package changes meaning."""
    k = ResKey.make("A", "52", " B ")
    assert k == ("A", 52, "B")
    assert tuple(k) == ("A", 52, "B")
    chain, resseq, icode = k
    assert (chain, resseq, icode) == ("A", 52, "B")
    assert k[0] == "A" and k[1] == 52 and k[2] == "B"
    assert len(k) == 3
    assert {k: 1}[("A", 52, "B")] == 1       # same hash as the plain tuple


def test_f408_the_residue_name_is_not_part_of_the_identity():
    """The same residue is CYS before and CYX after, and MCPB renames it
    again: the name is a label."""
    assert "resname" not in ResKey._fields
    assert ResKey.of({"chain": "A", "resseq": 52, "resname": "CYS"}) \
        == ResKey.of({"chain": "A", "resseq": 52, "resname": "CYX"})


def test_f408_label_and_dict_are_how_a_residue_travels():
    assert ResKey.make("A", 52).label() == "A:52"
    assert ResKey.make("A", 52, "B").label() == "A:52B"
    assert str(ResKey.make("A", 52, "B")) == "A:52B"
    assert ResKey.make("A", 52).as_dict() == {
        "chain": "A", "resseq": 52, "icode": ""}
    assert ResKey.make("A", 52).as_dict(resname="CYX", atom="SG") == {
        "chain": "A", "resseq": 52, "icode": "", "resname": "CYX",
        "atom": "SG"}


def test_f408_a_residue_with_no_number_is_not_a_residue():
    """Better an error than a key that silently matches nothing."""
    with pytest.raises((TypeError, ValueError)):
        ResKey.of({"chain": "A"})
    with pytest.raises((TypeError, ValueError)):
        ResKey.of({"chain": "A", "resseq": "not a number"})


def test_f408_index_builds_the_map_of_a_list_of_residues():
    from molechestra import reskey

    units = [{"chain": "A", "resseq": "52", "icode": None, "unit": "CY1"},
             {"chain": "A", "resseq": 56, "icode": "", "unit": "CY2"}]
    by_res = reskey.index(units)
    assert by_res[ResKey.make("A", 52)]["unit"] == "CY1"
    assert by_res[("A", 56, "")]["unit"] == "CY2"
    # and with an extractor, for the items that CARRY the residue
    bonds = [{"a": {"chain": "A", "resseq": 52, "icode": ""}, "n": 1}]
    assert reskey.index(bonds, key=lambda b: b["a"])[ResKey.make("A", 52)] \
        == bonds[0]


# --------------------------------------------------------------------------- #
# F408 in the flesh: the MCPB units of 'assemble'                             #
# --------------------------------------------------------------------------- #
def _cys(chain="A", resseq=52, icode=""):
    from molechestra.pdbio import Atom
    return Atom(record="ATOM", serial=1, name="SG", resname="CYS",
                chain=chain, resseq=resseq, x=0.0, y=0.0, z=0.0, element="S",
                icode=icode)


@pytest.mark.parametrize("icode_in_json", ["", None, " "])
@pytest.mark.parametrize("resseq_in_json", [52, "52"])
def test_f408_the_mcpb_unit_renames_the_residue_however_the_json_spells_it(
        icode_in_json, resseq_in_json):
    """`assemble` keyed the units by the RAW icode of the JSON that 'param'
    left on disk and looked them up with the NORMALISED one of the atom.

    A unit written with `icode: null` (or with the number as a string) did not
    match: the residue reached tleap as CYS instead of as the MCPB unit CY1,
    with the parameters of a free cysteine and without a word about it.
    """
    from molechestra.s08_assemble import apply_mcpb_units

    atoms = [_cys()]
    data = {"unidades": [{"chain": "A", "resseq": resseq_in_json,
                          "icode": icode_in_json, "unidad": "CY1"}]}
    assert apply_mcpb_units(atoms, data) == 1
    assert atoms[0].resname == "CY1"


def test_f408_the_insertion_code_still_tells_two_residues_apart():
    """Normalising must not rename 52 when the unit is of 52A."""
    from molechestra.s08_assemble import apply_mcpb_units

    atoms = [_cys(resseq=52, icode=""), _cys(resseq=52, icode="A")]
    data = {"unidades": [{"chain": "A", "resseq": 52, "icode": "A",
                          "unidad": "CY1"}]}
    assert apply_mcpb_units(atoms, data) == 1
    assert [at.resname for at in atoms] == ["CYS", "CY1"]


def test_f408_without_mcpb_data_nothing_is_touched():
    from molechestra.s08_assemble import apply_mcpb_units

    atoms = [_cys()]
    assert apply_mcpb_units(atoms, None) == 0
    assert apply_mcpb_units(atoms, {}) == 0
    assert atoms[0].resname == "CYS"


# --------------------------------------------------------------------------- #
# What the scientific review of F408 asked for                                #
# --------------------------------------------------------------------------- #
def test_f408_a_key_of_four_is_refused_instead_of_losing_the_name():
    """A key of 4 is (chain, resseq, icode, RESNAME). Dropping the name in
    silence would merge two different residues with the same number: the exact
    thing this module exists to stop."""
    with pytest.raises(TypeError, match="not part of the identity"):
        ResKey.of(("A", 52, "", "CYS"))
    # the way to build it is explicit
    assert (*ResKey.make("A", 52), "CYS") == ("A", 52, "", "CYS")


def test_f408_a_unit_with_no_name_does_not_rename():
    """`ren.get(k)` + `if u` was the old guard: an empty unit left the crystal
    name. Keeping it means a falsy name never reaches `at.resname`."""
    from molechestra.s08_assemble import apply_mcpb_units

    atoms = [_cys()]
    for empty in (None, ""):
        data = {"unidades": [{"chain": "A", "resseq": 52, "icode": "",
                              "unidad": empty}]}
        assert apply_mcpb_units(atoms, data) == 0
        assert atoms[0].resname == "CYS"
