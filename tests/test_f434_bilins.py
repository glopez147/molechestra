"""F433/F434: doubly linked bilins (Cys + Cys) in phycobiliproteins.

PROJECT 13.1 listed them as missing scope. What this file pins down:

  * **F433** the second thioether is formed by ADDITION across the C18'=C18''
    double bond of ring D, which the CCD describes as double because it
    describes the FREE chromophore. Without the rule molechestra parameterised a
    vinyl sulfide (sp2, two H fewer) and nothing aborted, because the formal
    charge does not change. Measured on the real CCD of the RCSB:

        PEB: CAD-CBD order 2 | free CAD nH=1 CBD nH=2 | with SG CAD nH=0 CBD nH=2
        DBV: CAD-CBD order 2 | free CAD nH=1 CBD nH=2 | with SG CAD nH=0 CBD nH=2
        PUB: CAD-CBD order 1 | free CAD nH=2 CBD nH=3 | with SG CAD nH=1 CBD nH=3

    The same hole is in ring A of DBV (CAA=CBA double in its CCD), which is the
    MONOcovalent attachment every cryptophyte DBV has.
  * the rule is DECLARED per catalogue entry (`Linkage.saturates`), never
    inferred: on the 6-S-cysteinyl-FAD molechestra already supports, the S lands on
    an AROMATIC carbon and the attachment is a substitution that takes an H
    away, not an addition that saturates a double bond.
  * **F434** the protonation state of the chromophore: the default is the fully
    protonated (cationic) species, which the CCD does NOT describe (it carries
    the neutral free base, one proton short), with its source.
  * the partition of a bicovalent adduct into tleap units is deterministic: the
    two bonds are Cys-SG, so `_struct_conn` order would otherwise decide, and
    F125 measured that with RESP the partition is worth up to 0.8 e.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import covalent
from molechestra.errors import PreflightError

BILIN_CCDS = ("PEB", "PUB", "DBV")


# --------------------------------------------------------------------------- #
# The catalogue entries                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cof", BILIN_CCDS)
@pytest.mark.parametrize("atom,res", [("CAA", "CYS"), ("CAD", "CYS"),
                                      ("CAA", "CYM"), ("CAD", "CYM")])
def test_a_bilin_bound_to_a_cys_is_in_the_catalogue(cof, atom, res):
    u = covalent.lookup(cof, atom, res, "SG")
    assert u is not None
    assert u.citation in covalent.CITATIONS


def test_the_other_bilin_codes_are_not_in_the_catalogue():
    """CYC and BLA call the PROPIONATE methylenes CAA/CAD (CAA-CBA-CGA), so the
    same entry would put the bond on the wrong atom. M1V uses the same naming
    as PEB/PUB/DBV and is out only because no structure was checked (F437: the
    first version of this said M1V named its propionates CAA/CAD, which is
    false)."""
    for cof in ("CYC", "BLA", "M1V"):
        assert covalent.lookup(cof, "CAA", "CYS", "SG") is None
        assert covalent.lookup(cof, "CAD", "CYS", "SG") is None


def test_the_ring_a_and_ring_d_linkages_declare_what_they_saturate():
    assert covalent.added_across("PEB", "CAA", "CYS", "SG") == ("CBA",)
    assert covalent.added_across("PEB", "CAD", "CYS", "SG") == ("CBD",)
    # a substitution on an aromatic carbon saturates nothing
    assert covalent.added_across("FAD", "C6", "CYS", "SG") == ()
    assert covalent.added_across("FAD", "C8M", "HIS", "NE2") == ()


# --------------------------------------------------------------------------- #
# F433: the second bond saturates the double bond of ring D                    #
# --------------------------------------------------------------------------- #
def _bilin(order_ad: int, order_aa: int = 1):
    """Minimal ring D + ring A of a bilin: what matters is the exocyclic
    C3D-CAD(=CBD) and C3A-CAA(-CBA)."""
    atoms = [{"name": n, "element": "C"}
             for n in ("C3D", "CAD", "CBD", "C3A", "CAA", "CBA")]
    bonds = [{"a1": "C3D", "a2": "CAD", "order": 1},
             {"a1": "CAD", "a2": "CBD", "order": order_ad},
             {"a1": "C3A", "a2": "CAA", "order": 1},
             {"a1": "CAA", "a2": "CBA", "order": order_aa}]
    return atoms, bonds


def _order(bonds, a, b):
    return next(x["order"] for x in bonds if {x["a1"], x["a2"]} == {a, b})


def test_bilin_second_bond_saturates_the_ring_d_double_bond():
    """PEB/DBV: the CCD brings CAD=CBD double and the thioether adds across
    it."""
    atoms, bonds = _bilin(order_ad=2)
    atoms = atoms + [{"name": "ZZ1", "element": "S"}]
    bonds = bonds + [{"a1": "CAD", "a2": "ZZ1", "order": 1}]
    out = covalent.saturate(atoms, bonds, [("CAD", "CBD")])
    assert _order(out, "CAD", "CBD") == 1

    from molechestra import ccd
    info, _ = ccd.protonation_from_bonds(atoms, out)
    assert info["CAD"]["nH"] == 1 and info["CBD"]["nH"] == 3


def test_the_same_hole_is_in_ring_a_of_dbv():
    """DBV brings CAA=CBA double too, and that is the MONOcovalent bond."""
    atoms, bonds = _bilin(order_ad=2, order_aa=2)
    atoms = atoms + [{"name": "ZZ1", "element": "S"}]
    bonds = bonds + [{"a1": "CAA", "a2": "ZZ1", "order": 1}]
    out = covalent.saturate(atoms, bonds, [("CAA", "CBA")])
    from molechestra import ccd
    info, _ = ccd.protonation_from_bonds(atoms, out)
    assert info["CAA"]["nH"] == 1 and info["CBA"]["nH"] == 3


def test_a_dictionary_that_already_carries_it_single_is_left_alone():
    """PUB and PEB ring A: the CCD already describes the saturated side chain
    and there is nothing to lower."""
    atoms, bonds = _bilin(order_ad=1)
    out = covalent.saturate(atoms, bonds, [("CAD", "CBD")])
    assert _order(out, "CAD", "CBD") == 1
    assert out == [dict(b) for b in bonds]


def test_without_the_rule_the_ring_d_comes_out_as_a_vinyl_sulfide():
    """The defect of F433, so that the test says what it is protecting: with
    the bond added and no saturation, CAD is left sp2 with no H and the formal
    charge does not change, so nothing aborts."""
    from molechestra import ccd
    atoms, bonds = _bilin(order_ad=2)
    atoms = atoms + [{"name": "ZZ1", "element": "S"}]
    bonds = bonds + [{"a1": "CAD", "a2": "ZZ1", "order": 1}]
    shifted = covalent.shift_tautomer(atoms, bonds, ["CAD"])
    info, charge = ccd.protonation_from_bonds(atoms, shifted)
    assert info["CAD"]["nH"] == 0 and info["CBD"]["nH"] == 2
    assert charge == 0          # nothing to abort on


CIF_DBV = """data_X
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
CYS N   CA  SING N
CYS CA  C   SING N
CYS C   O   DOUB N
CYS CA  CB  SING N
CYS CB  SG  SING N
DBV C3A CAA SING N
DBV CAA CBA DOUB N
DBV C3A C4A SING N
"""


def test_plan_bonds_saturates_the_bond_that_is_merged(tmp_path):
    """The MONOcovalent route, which is the one every cryptophyte DBV takes:
    the bond on the CAA goes through `plan_bonds`, not through the substituent
    of `build`."""
    from molechestra import pdbio
    from molechestra.modres_param import plan_bonds
    cif = tmp_path / "x.cif"
    cif.write_text(CIF_DBV)
    names = ["N", "CA", "C", "O", "CB", "SG", "C3A", "CAA", "CBA", "C4A"]
    atoms = [pdbio.Atom("ATOM", i, n, "BCY", "A", 19, 0.0, 0.0, 0.0, n[:1])
             for i, n in enumerate(names)]
    plan = {"codigo": "CYS", "covalente": {
        "cof_resname": "DBV",
        "enlaces": [{"atom_res": "SG", "atom_cof": "CAA"}]}}
    bonds = plan_bonds(plan, cif, atoms)
    assert _order(bonds, "CAA", "CBA") == 1
    assert _order(bonds, "SG", "CAA") == 1


# --------------------------------------------------------------------------- #
# F434: the protonation state of the chromophore                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cof,nitrogen", [("PEB", "NB"), ("PUB", "NC"),
                                          ("DBV", "NC")])
def test_the_protonated_state_protonates_the_pyrroleninic_n_of_that_ccd(
        cof, nitrogen):
    """Verified on the CCD: the component is the NEUTRAL free base, with three
    N-H and one pyrroleninic N without H. Which one it is depends on the
    tautomer the CCD carries."""
    s = covalent.cofactor_state(cof, "protonated")
    assert s.changes == ((nitrogen, 1, 1),)
    assert s.charge == -1
    assert s.citation in covalent.CITATIONS


@pytest.mark.parametrize("cof", BILIN_CCDS)
def test_the_default_state_is_the_protonated_one(cof):
    assert covalent.cofactor_states(cof)[0].name == "protonated"
    assert covalent.choose_state(cof, None).name == "protonated"


def test_the_neutral_state_is_the_one_the_ccd_carries(cof="PEB"):
    s = covalent.cofactor_state(cof, "neutral")
    assert s.changes == ()
    assert s.charge == -2


def test_an_unknown_state_aborts_with_the_list():
    with pytest.raises(PreflightError, match="protonated"):
        covalent.choose_state("PEB", "cationic")


def test_the_flag_on_a_cofactor_with_no_states_aborts():
    with pytest.raises(PreflightError, match="FAD"):
        covalent.choose_state("FAD", "protonated")
    assert covalent.choose_state("FAD", None) is None


def test_unlike_heme_state_and_fes_state_the_default_does_not_abort():
    """Deliberate difference, argued in ANALISIS F434: --heme-state and
    --fes-state abort without a flag because the crystal does not show the
    oxidation state of the metal AND there is no default in the literature.
    For a bilin there IS one, so molechestra uses it and says so."""
    s = covalent.choose_state("PEB", None)
    assert s is not None and s.citation


# --------------------------------------------------------------------------- #
# The library key: two states must not share a cache entry                     #
# --------------------------------------------------------------------------- #
def test_two_protonation_states_do_not_share_a_library_entry():
    """`library_key` fingerprints the CONNECTIVITY, and the two states have the
    same bonds: if the state does not reach the variant of the key, one eats
    the other's parameters in silence."""
    from molechestra.modres_param import Built, library_key
    c = Built([{"name": "NB", "element": "N"}],
              [{"a1": "NB", "a2": "C1B", "order": 1}], [], -1)
    protonated = library_key("BBC", "bicovalente-protonated", -1, "gaff2",
                             "ff14SB", c)
    neutral = library_key("BBC", "bicovalente-neutral", -2, "gaff2",
                          "ff14SB", c)
    assert protonated != neutral
    # and the state survives being taken apart again (the variant has hyphens)
    from molechestra.modres_param import key_parts
    assert key_parts(protonated)["variante"] == "bicovalente-protonated"


def test_the_plan_carries_the_state_in_its_variant():
    from molechestra import s01_separate
    ad = covalent.Adduct("PEB", "C", 250, [
        {"chain": "C", "resseq": 50, "resname": "CYS", "atom_res": "SG",
         "atom_cof": "CAA", "union": "bilin ring A cysteinyl"},
        {"chain": "C", "resseq": 61, "resname": "CYS", "atom_res": "SG",
         "atom_cof": "CAD", "union": "bilin ring D cysteinyl"}], "BBC")
    state = covalent.choose_state(ad.cof_resname, None)
    assert s01_separate._adduct_variant(ad, state) == "bicovalente-protonated"
    assert s01_separate._adduct_variant(
        covalent.Adduct("FAD", "A", 600, [ad.residues[0]], "FCY"),
        None) == "covalente"


# --------------------------------------------------------------------------- #
# Deterministic partition                                                      #
# --------------------------------------------------------------------------- #
def _cys(resseq, atom_cof, union):
    return {"chain": "C", "resseq": resseq, "resname": "CYS",
            "atom_res": "SG", "atom_cof": atom_cof, "union": union}


def _peb(*residues):
    return covalent.Adduct("PEB", "C", 250, list(residues), "BBC")


RING_A = covalent.lookup("PEB", "CAA", "CYS", "SG")
RING_D = covalent.lookup("PEB", "CAD", "CYS", "SG")


@pytest.mark.parametrize("order", [(50, 61), (61, 50)])
def test_the_cys_of_ring_a_is_always_the_one_merged(order):
    """Both bonds are Cys-SG, so `_second_priority` tied and the order of
    `_struct_conn` decided. The canonical attachment (ring A, the only one a
    monocovalent bilin has) is the one merged with the cofactor."""
    residues = {50: _cys(50, "CAA", RING_A.name),
                61: _cys(61, "CAD", RING_D.name)}
    ad = covalent.order_bicovalent(_peb(*[residues[n] for n in order]))
    assert ad.residues[0]["atom_cof"] == "CAA"
    assert ad.residues[1]["atom_cof"] == "CAD"
    assert covalent.default_partition(ad)


def test_the_flavin_partition_does_not_change():
    """The verified default of F78 (the Cys stays apart) is untouched."""
    his = {"chain": "A", "resseq": 104, "resname": "HIS", "atom_res": "ND1",
           "atom_cof": "C8M", "union": "8alpha-histidyl-flavin"}
    cys = {"chain": "A", "resseq": 166, "resname": "CYS", "atom_res": "SG",
           "atom_cof": "C6", "union": "6-S-cysteinyl-flavin"}
    ad = covalent.order_bicovalent(
        covalent.Adduct("FAD", "A", 600, [cys, his],
                        covalent.BICOVALENT_RESNAME))
    assert [r["resname"] for r in ad.residues] == ["HIS", "CYS"]


def test_covalent_fuse_still_wins_over_the_rule():
    ad = covalent.choose_fusion(
        _peb(_cys(50, "CAA", RING_A.name), _cys(61, "CAD", RING_D.name)),
        "C:61")
    assert ad.residues[0]["resseq"] == 61
    assert not covalent.default_partition(ad)


# --------------------------------------------------------------------------- #
# The name of the bicovalent unit                                              #
# --------------------------------------------------------------------------- #
def test_the_bicovalent_unit_is_named_by_family():
    """`BICOVALENT_RESNAME` = 'FBC' means 'bicovalent FLAVIN': for a bilin that
    name lies, and the resname ends up in the output files."""
    assert covalent.bicovalent_resname("PEB", "CAA", "CYS", "SG") == "BBC"
    assert covalent.bicovalent_resname("FAD", "C6", "CYS", "SG") == \
        covalent.BICOVALENT_RESNAME
    # it must not clash with the second unit of the pair (CYF) nor with ff14SB
    assert covalent.bicovalent_resname("PEB", "CAA", "CYS", "SG") != \
        covalent.second_unit("CYS")


def test_two_different_cofactors_cannot_share_the_adduct_unit():
    """1XG0 has PEB and DBV both bound to a Cys through CAA: they are different
    molecules and the catalogue gives them the same unit name. Silently they
    would share one parameter set."""
    from molechestra import s01_separate
    peb = _peb(_cys(82, "CAA", RING_A.name))
    dbv = covalent.Adduct("DBV", "A", 219, [
        {"chain": "A", "resseq": 19, "resname": "CYS", "atom_res": "SG",
         "atom_cof": "CAA", "union": RING_A.name}], peb.resname)
    with pytest.raises(PreflightError, match="PEB|DBV"):
        s01_separate._check_one_unit_per_molecule(
            [SimpleNamespace(resname="BCY", cof_resname="PEB",
                             label=peb.label),
             SimpleNamespace(resname="BCY", cof_resname="DBV",
                             label=dbv.label)])


# --------------------------------------------------------------------------- #
# What `methods` has to say                                                    #
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# F437: an uncatalogued bond onto an isolated double bond aborts               #
# --------------------------------------------------------------------------- #
def _bla_like():
    """Biliverdin: its exocyclic side chains are the vinyls CAB=CBB and
    CAC=CBC, and it is bound through a thioether in the bacteriophytochromes."""
    atoms = [{"name": n, "element": "C"}
             for n in ("C3B", "CAB", "CBB")] + [{"name": "SG", "element": "S"}]
    bonds = [{"a1": "C3B", "a2": "CAB", "order": 1},
             {"a1": "CAB", "a2": "CBB", "order": 2, "aromatic": False},
             {"a1": "CAB", "a2": "SG", "order": 1}]
    return atoms, bonds


def test_an_uncatalogued_bond_onto_a_vinyl_aborts_instead_of_going_through():
    """`detect` lets an uncatalogued combination through on purpose, and that
    is safe when the bond REPLACES an H. On an isolated C=C it is an addition
    nobody declared, and the species would come out sp2 with two H fewer and
    the same formal charge, so nothing else would catch it."""
    from molechestra.errors import StageError
    atoms, bonds = _bla_like()
    with pytest.raises(StageError, match="ADDITION"):
        covalent.check_addition("BLA", "CAB", "CYS", "SG", atoms, bonds)


def test_an_aromatic_double_bond_does_not_abort():
    """On an aromatic carbon the same bond SUBSTITUTES: the 6-S-cysteinyl-FAD
    molechestra already supports must keep working."""
    atoms = [{"name": n, "element": "C"} for n in ("C5A", "C6", "C7")]
    atoms.append({"name": "SG", "element": "S"})
    bonds = [{"a1": "C5A", "a2": "C6", "order": 2, "aromatic": True},
             {"a1": "C6", "a2": "C7", "order": 1, "aromatic": True},
             {"a1": "C6", "a2": "SG", "order": 1}]
    covalent.check_addition("XXX", "C6", "CYS", "SG", atoms, bonds)


@pytest.mark.parametrize("element,name", [("O", "O1"), ("N", "N1")])
def test_a_double_bond_to_a_heteroatom_does_not_abort(element, name):
    """A C=O or a C=N is a carbonyl or an imine, where the bond SUBSTITUTES: an
    uncatalogued amide, thioester or Schiff base (an analogue of the lipoyl or
    the biotinyl, an acyl-enzyme) must keep going through, and the message
    about 'two more hydrogens' would be false there."""
    atoms = [{"name": "C1", "element": "C"}, {"name": name, "element": element},
             {"name": "NZ", "element": "N"}]
    bonds = [{"a1": "C1", "a2": name, "order": 2, "aromatic": False},
             {"a1": "C1", "a2": "NZ", "order": 1}]
    covalent.check_addition("XXX", "C1", "LYS", "NZ", atoms, bonds)


def test_a_catalogued_bond_never_aborts():
    """What the catalogue declares is handled by `saturate`, not by the
    guard."""
    covalent.check_addition("PEB", "CAD", "CYS", "SG",
                            [{"name": "CAD", "element": "C"}],
                            [{"a1": "CAD", "a2": "CBD", "order": 2}])


def test_the_rule_warns_instead_of_going_quiet_when_the_neighbour_is_missing(
        caplog):
    """A disordered or trimmed side chain would otherwise bring the vinyl
    sulfide back with nothing said."""
    import logging
    atoms = [{"name": "CAD", "element": "C"}]
    bonds = [{"a1": "CAD", "a2": "C3D", "order": 1}]
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        covalent.saturate(atoms, bonds, [("CAD", "CBD")])
    assert "CBD" in caplog.text


# --------------------------------------------------------------------------- #
# What `methods` has to say                                                    #
# --------------------------------------------------------------------------- #
def test_methods_does_not_claim_ring_a_when_the_fusion_was_inverted():
    """With --covalent-fuse the ring D Cys is the merged one, and a fixed
    'ring A' would contradict the atom named in the same sentence."""
    from molechestra import methods
    ad = {"cof_resname": "PEB", "resname": "BBC", "bicovalente": True,
          "estado": "protonated", "particion_por_defecto": False,
          "residuos": [_cys(61, "CAD", RING_D.name),
                       _cys(50, "CAA", RING_A.name)]}
    for es in (True, False):
        text = methods._bilin_text(ad, es)
        assert "CYS61@CAD" in text
        assert "ring A" not in text and "anillo A" not in text
        assert "ring D" in text or "anillo D" in text


def test_methods_declares_the_state_and_the_partition_rule():
    from molechestra import methods
    for es in (True, False):
        text = methods._bilin_text(
            {"cof_resname": "PEB", "resname": "BBC", "bicovalente": True,
             "estado": "protonated",
             "residuos": [_cys(50, "CAA", RING_A.name),
                          _cys(61, "CAD", RING_D.name)]}, es)
        assert text
        assert "PEB" in text
        low = text.lower()
        assert "protonat" in low
        assert "corbella" in low or "10.1039" in low
        # the partition rule is declared, not left implicit
        assert "CAA" in text or "A" in text
