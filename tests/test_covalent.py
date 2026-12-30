"""Tests for cofactors covalently bound to the chain (covalent.py).

What is protected:
  * that the covalent bond is detected ONLY from the mmCIF `_struct_conn` and
    never from geometry (a short contact is not a bond);
  * that the adduct is built as ONE unit with the residue and the cofactor
    together, which is what lets parmchk2 generate the parameters across it;
  * **the tautomer shift**: the HIS `_chem_comp_bond` carries a fixed
    tautomer (ND1=CE1, H on NE2). If the cofactor binds ND1, the valence
    rules read it as imidazolium and the adduct comes out one charge short.
    Measured on 3D2H: it gave -1 instead of -2, without anything failing;
  * that a BIcovalent adduct is built with its TWO bonds (F78), and that
    `--covalent-link` no longer leaves one of the two unmodelled.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import covalent, pdbio
from molechestra.errors import PreflightError, StageError


def _at(name, resname, chain, resseq, x=0.0):
    return pdbio.Atom("ATOM", 0, name, resname, chain, resseq, x, 0.0, 0.0,
                      name[:1])


def _adduct(residues, resname="FHI", cof="FAD", num=600, chain="A"):
    return covalent.Adduct(cof, chain, num, residues, resname)


def _res(chain="A", resseq=422, resname="HIS", atom_res="NE2",
         atom_cof="C8M", linkage="8alfa-histidil-flavina"):
    return {"chain": chain, "resseq": resseq, "resname": resname,
            "atom_res": atom_res, "atom_cof": atom_cof, "union": linkage}


# --------------------------------------------------------------------------- #
# Catalogue                                                                    #
# --------------------------------------------------------------------------- #
def test_catalogue_is_consistent():
    names, resnames = set(), set()
    for u in covalent.CATALOGUE:
        assert u.name not in names
        names.add(u.name)
        assert u.cofactor and u.residue and u.res_atom
        assert len(u.resname) == 3, u.name
        resnames.add(u.resname)
        if u.citation:
            assert u.citation in covalent.CITATIONS, u.name
    assert len(resnames) == len(covalent.CATALOGUE)   # one resname per linkage
    assert covalent.BICOVALENT_RESNAME not in resnames


@pytest.mark.parametrize("cof,ac,res,ar,expected", [
    ("FAD", "C8M", "HIS", "NE2", "8alpha-histidyl-flavin"),
    ("FAD", "C8M", "HID", "ND1", "8alpha-histidyl-flavin"),
    ("FMN", "C8M", "CYS", "SG", "8alpha-cysteinyl-flavin"),
    ("FAD", "C6", "CYS", "SG", "6-S-cysteinyl-flavin"),
    ("LPA", "C1", "LYS", "NZ", "lipoyl-lysine"),
    ("BTN", "C11", "LYS", "NZ", "biotinyl-lysine"),
])
def test_finds_the_right_linkage(cof, ac, res, ar, expected):
    u = covalent.lookup(cof, ac, res, ar)
    assert u is not None and u.name == expected


def test_a_nonexistent_combination_does_not_invent_a_linkage():
    assert covalent.lookup("FAD", "C8M", "TRP", "NE1") is None


# --------------------------------------------------------------------------- #
# The tautomer shift (the silent error)                                       #
# --------------------------------------------------------------------------- #
#: the HIS imidazole as the CCD describes it: ND1=CE1, the H on NE2
IMIDAZOLE = [
    {"a1": "CG", "a2": "ND1", "order": 1},
    {"a1": "ND1", "a2": "CE1", "order": 2},
    {"a1": "CE1", "a2": "NE2", "order": 1},
    {"a1": "CD2", "a2": "NE2", "order": 1},
    {"a1": "CG", "a2": "CD2", "order": 2},
    {"a1": "CB", "a2": "CG", "order": 1},
]
HIS_ATOMS = [{"name": n, "element": n[:1]}
              for n in ("CB", "CG", "ND1", "CD2", "CE1", "NE2", "C8M")]


def _sum(bonds, atom_name):
    return sum(b["order"] for b in bonds if atom_name in (b["a1"], b["a2"]))


def test_binding_nd1_shifts_the_double_bond():
    """3D2H: the cofactor binds ND1, which the CCD already gives a double bond."""
    bonds = IMIDAZOLE + [{"a1": "ND1", "a2": "C8M", "order": 1}]
    out = covalent.shift_tautomer(HIS_ATOMS, bonds, ["ND1", "C8M"])
    assert _sum(out, "ND1") == 3        # no longer hypervalent (it was 4)
    assert _sum(out, "NE2") == 3        # takes the double bond and loses its H
    double = {(b["a1"], b["a2"]) for b in out if b["order"] == 2}
    assert ("CE1", "NE2") in double and ("ND1", "CE1") not in double


def test_binding_ne2_changes_nothing():
    """1VAO: the cofactor binds NE2, which was already the one carrying the H."""
    bonds = IMIDAZOLE + [{"a1": "NE2", "a2": "C8M", "order": 1}]
    out = covalent.shift_tautomer(HIS_ATOMS, bonds, ["NE2", "C8M"])
    assert [b["order"] for b in out] == [b["order"] for b in bonds]


def test_the_tautomer_leaves_the_adduct_neutral():
    """The test that matters: the formal charge of the N-substituted imidazole."""
    from molechestra import ccd
    atoms = [dict(a, x=0.0, y=0.0, z=0.0) for a in HIS_ATOMS]
    for linked in ("ND1", "NE2"):
        bonds = IMIDAZOLE + [{"a1": linked, "a2": "C8M", "order": 1}]
        out = covalent.shift_tautomer(atoms, bonds, [linked, "C8M"])
        _, charge = ccd.protonation_from_bonds(atoms, out)
        assert charge == 0, f"bound through {linked} it should be neutral"


def test_without_the_shift_nd1_would_be_charged():
    """Records the error being fixed: without shifting the tautomer, binding
    through ND1 gives an imidazolium and the adduct loses a negative charge."""
    from molechestra import ccd
    atoms = [dict(a, x=0.0, y=0.0, z=0.0) for a in HIS_ATOMS]
    bonds = IMIDAZOLE + [{"a1": "ND1", "a2": "C8M", "order": 1}]
    _, charge = ccd.protonation_from_bonds(atoms, bonds)
    assert charge == 1


def test_warns_if_it_cannot_shift(caplog):
    import logging
    atoms = [{"name": n, "element": n[:1]} for n in ("N1", "C2", "CX")]
    bonds = [{"a1": "N1", "a2": "C2", "order": 3},
             {"a1": "N1", "a2": "CX", "order": 1}]
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        covalent.shift_tautomer(atoms, bonds, ["N1"])
    assert "check it" in caplog.text or "checked by hand" in caplog.text


# --------------------------------------------------------------------------- #
# Bicovalent                                                                   #
# --------------------------------------------------------------------------- #
def test_bicovalent_on_one_chain_no_longer_aborts():
    """F78: the bicovalent adduct is modelled with its TWO bonds (the second
    residue is a separate unit joined with `bond`; see test_bicovalent.py)."""
    ad = _adduct([_res(resseq=104, atom_res="ND1"),
                  _res(resseq=166, resname="CYS", atom_res="SG",
                       atom_cof="C6")], resname=covalent.BICOVALENT_RESNAME)
    covalent.check(ad, SimpleNamespace())


def test_covalent_link_on_a_bicovalent_aborts():
    """F78: modelling only one of the two bonds left the other at 1.76 A WITHOUT
    a bond (Cys166@SG - FAD@C6 in 3D2H). It is no longer an acceptable approximation."""
    ad = _adduct([_res(resseq=104, atom_res="ND1"),
                  _res(resseq=166, resname="CYS", atom_res="SG",
                       atom_cof="C6")], resname=covalent.BICOVALENT_RESNAME)
    with pytest.raises(PreflightError) as e:
        covalent.choose_linkage(ad, "A:104")
    assert ("CYS166@SG" in str(e.value)
            and "without --covalent-link" in str(e.value))


def test_covalent_link_to_a_missing_residue_aborts():
    ad = _adduct([_res(resseq=104), _res(resseq=166)],
                 resname=covalent.BICOVALENT_RESNAME)
    with pytest.raises(PreflightError, match="Available"):
        covalent.choose_linkage(ad, "A:999")


def test_adduct_across_two_chains_aborts():
    ad = _adduct([_res(chain="A"), _res(chain="B", resseq=500)])
    with pytest.raises(StageError, match="different chains"):
        covalent.check(ad, SimpleNamespace())


def test_more_than_two_bonds_aborts():
    ad = _adduct([_res(resseq=1), _res(resseq=2), _res(resseq=3)])
    with pytest.raises(StageError, match="3 residues"):
        covalent.check(ad, SimpleNamespace())


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
def test_without_cofactor_there_are_no_adducts(tmp_path):
    assert covalent.detect(tmp_path / "x.cif", None, []) == []


def test_a_pdb_without_struct_conn_gives_no_adducts(tmp_path):
    f = tmp_path / "x.pdb"
    f.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n")
    assert covalent.detect(f, "FAD", [_at("N", "ALA", "A", 1)]) == []


def test_label_and_summary_are_readable():
    ad = _adduct([_res()])
    assert "FAD600(A)" in ad.label and "HIS422@NE2" in ad.label
    assert "-> FHI" in covalent.summary([ad])


def test_list_is_serialisable():
    import json
    json.dumps(covalent.list_all())


# --------------------------------------------------------------------------- #
# Citations: none dangling                                                     #
# --------------------------------------------------------------------------- #
def test_no_dangling_citation_in_the_three_catalogues():
    """`methods` dumps these citations into a publishable section: a key that does
    not exist would blow up there, and an unverified citation is worse still.
    The three catalogues share the rule."""
    from molechestra import modres, reactions
    for mod in (covalent, modres, reactions):
        catalogue = mod.CATALOGUE
        for e in catalogue:
            if getattr(e, "citation", None):
                assert e.citation in mod.CITATIONS, f"{mod.__name__}: {e.citation}"
            for v in getattr(e, "variants", ()) or ():
                if getattr(v, "citation", None):
                    assert v.citation in mod.CITATIONS, f"{mod.__name__}: {v.citation}"
            for c in getattr(e, "criteria", ()) or ():
                if getattr(c, "citation", None):
                    assert c.citation in mod.CITATIONS, f"{mod.__name__}: {c.citation}"
            for k in getattr(e, "support", ()) or ():
                assert k in mod.CITATIONS, f"{mod.__name__}: {k}"
    # the protonation states of a cofactor (F434) carry citations too, and
    # `methods` pours them into the same section
    for states in covalent.COFACTOR_STATES.values():
        for s in states:
            if s.citation:
                assert s.citation in covalent.CITATIONS, s.citation
            for k in s.support:
                assert k in covalent.CITATIONS, k


def test_no_citation_is_dead_weight():
    """The other direction: a reference nobody points at is one nobody checked
    against what it is supposed to say."""
    used: set = set()
    for u in covalent.CATALOGUE:
        used |= {u.citation} | set(u.support)
    for states in covalent.COFACTOR_STATES.values():
        for s in states:
            used |= {s.citation} | set(s.support)
    assert set(covalent.CITATIONS) <= used - {None}


def test_every_citation_has_a_doi_or_full_reference():
    """A citation without a DOI is almost always one written from memory."""
    from molechestra import modres, reactions
    for mod in (covalent, modres, reactions):
        for key, citation_text in mod.CITATIONS.items():
            assert "doi:" in citation_text.lower(), f"{mod.__name__}:{key} without DOI"
            assert any(ch.isdigit() for ch in citation_text), key
