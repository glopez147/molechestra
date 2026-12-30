"""Tests for the cofactor aliases and the published parameters.

What is protected:
  * that the same cofactor under another name (NADPH = NDP = NPH = TPNH) is
    RECOGNISED and REUSED, adjusting the resname instead of re-parameterising;
  * that easily confused pairs NEVER cross: NAD+/NADH, NADP+/NADPH,
    FAD/FADH2, FAD/arabino-FAD, FMN/FMNH2;
  * that Ryde's published parameters are really in the repo (no longer
    placeholders) and are resolved with --cofactor nadph-ryde;
  * that the Gready set is marked unusable (non-integer charges) and that the
    reduced FADH(-) cannot pass as oxidised FAD.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from molechestra import cofactor_aliases as ca
from molechestra.paramcache import ParamLibrary, published_packages


# --------------------------------------------------------------------------- #
# Recognising the same species under any name                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["NADPH", "NDP", "ndp", "NPH", "TPNH",
                                    "nadph", "NADP-reducido"])
def test_recognises_nadph_by_all_its_names(name):
    e = ca.lookup(name)
    assert e is not None and e.code == "NDP"
    assert e.charge_ph7 == -4
    assert e.reactive == "C4N"


@pytest.mark.parametrize("name,code", [
    ("NADH", "NAI"), ("NAI", "NAI"), ("NAH", "NAI"), ("DPNH", "NAI"),
    ("NAD+", "NAD"), ("NAD", "NAD"), ("NAJ", "NAD"),
    ("NADP+", "NAP"), ("NADP", "NAP"), ("NAP", "NAP"),
    ("FAD", "FAD"), ("FADox", "FAD"),
    ("FADH2", "FDA"), ("FDA", "FDA"),
    ("FMN", "FMN"), ("FMNH2", "FNR"), ("FNR", "FNR"),
    ("riboflavin", "RBF"),
    ("SAM", "SAM"), ("AdoMet", "SAM"),
    ("PLP", "PLP"), ("TPP", "TPP"), ("ThDP", "TPP"),
    ("CoA", "COA"), ("acetyl-CoA", "ACO"), ("heme", "HEM"),
])
def test_resolves_names_to_the_canonical_code(name, code):
    e = ca.lookup(name)
    assert e is not None and e.code == code


def test_unknown_name_is_not_invented():
    assert ca.lookup("ZZZ") is None
    assert ca.alias_of("ZZZ") == ["ZZZ"]


def test_aliases_fit_in_a_resname():
    """A PDB resname / .lib unit is at most 4 characters."""
    for e in ca.SPECIES:
        for n in ca.alias_of(e.code):
            assert len(n) <= 4, (e.code, n)


def test_ccd_code_beats_a_foreign_alias():
    """'FAD' is the code of oxidised FAD; it must not resolve to FADH2 just
    because it is mentioned among its aliases."""
    assert ca.lookup("FAD").code == "FAD"
    assert ca.lookup("NAD").code == "NAD"


# --------------------------------------------------------------------------- #
# Do NOT confuse similar species                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("a,b", [
    ("NAD", "NAI"),     # NAD+ vs NADH: one letter apart, 2 H
    ("NAP", "NDP"),     # NADP+ vs NADPH: ditto
    ("FAD", "FDA"),     # FAD vs FADH2
    ("FMN", "FNR"),     # FMN vs FMNH2
    ("FAD", "FAS"),     # FAD vs arabino-FAD
    ("NAI", "NAX"),     # NADH vs tetrahydro
    ("NDP", "TXP"),     # NADPH vs tetrahydro-NADP
    ("SAM", "SAH"),
])
def test_does_not_cross_distinct_species(a, b):
    assert not ca.same_species(a, b)


def test_nad_and_naj_are_the_same_compound():
    """Same InChIKey in the CCD: NAJ is the acid form of NAD+."""
    assert ca.lookup("NAD").inchikey == ca.lookup("NAJ").inchikey
    assert ca.same_species("NAD", "NAJ")


def test_fad_and_fas_differ_only_in_stereo():
    """They share the first 14 characters of the InChIKey (same skeleton): that
    is why the comparison uses the FULL InChIKey."""
    fad, fas = ca.lookup("FAD"), ca.lookup("FAS")
    assert fad.inchikey[:14] == fas.inchikey[:14]
    assert fad.inchikey != fas.inchikey
    assert not ca.same_species("FAD", "FAS")


def test_every_species_has_a_valid_inchikey():
    for e in ca.SPECIES:
        assert len(e.inchikey) == 27, e.code
        assert e.inchikey[14] == "-" and e.inchikey[25] == "-", e.code


def test_no_duplicate_inchikeys_except_the_declared_ones():
    """Two species with the same InChIKey are interchangeable; the only such
    pair in the table is NAD/NAJ, and NAJ is listed as an alias, not a species."""
    keys = [e.inchikey for e in ca.SPECIES]
    assert len(keys) == len(set(keys))


# --------------------------------------------------------------------------- #
# Chemical identity warnings                                                   #
# --------------------------------------------------------------------------- #
def test_warns_if_the_charge_is_not_the_expected_one(caplog):
    """The typical mistake: having confused the redox state."""
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ca.warn_charge("NDP", -2)          # NADPH should be -4
    assert any("deduced charge" in r.getMessage() for r in caplog.records)


def test_silent_if_the_charge_matches(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ca.warn_charge("NDP", -4)
        ca.warn_charge("FAD", -2)
    assert not caplog.records


def test_warns_c4n_on_a_flavin(caplog):
    """The real 3ZDN case: the molechestra default is C4N (NADPH) and in a
    flavin the reactive atom is N5."""
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ca.warn_reactive("FAD", "C4N")
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "N5" in msgs


def test_silent_if_the_reactive_atom_is_the_usual_one(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ca.warn_reactive("FAD", "N5")
        ca.warn_reactive("NDP", "C4N")
    assert not caplog.records


# --------------------------------------------------------------------------- #
# Renaming the resname in parameter files                                      #
# --------------------------------------------------------------------------- #
def test_renaming_lib_changes_the_unit_and_not_the_atom_names():
    lib = ('!!index array str\n'
           ' "NDP"\n'
           '!entry.NDP.unit.atoms table  str name  str type\n'
           ' "NDP1" "c3" 0 1\n'
           ' "PA" "p5" 0 1\n'
           '!entry.NDP.unit.connectivity table  int atom1x\n')
    out = ca.rename_lib(lib, "NDP", "NPH")
    assert "!entry.NPH.unit.atoms" in out
    assert "!entry.NPH.unit.connectivity" in out
    assert ' "NPH"\n' in out
    assert '"NDP1"' in out              # the ATOM name is not touched
    assert "!entry.NDP." not in out


def test_renaming_lib_is_idempotent():
    t = '!entry.NPH.unit.atoms table\n'
    assert ca.rename_lib(t, "NPH", "NPH") == t


def test_renaming_lib_works_on_the_real_library():
    """The .lib left by the 5G6R run must be renameable."""
    real = (Path(__file__).resolve().parents[1] / "molechestra" / "cofactors" /
            "cofactors" / "ndp-qm4-gaff-n74" / "ndp-qm4-gaff-n74.lib")
    if not real.exists():
        pytest.skip("the local library does not have the parameterised NADPH")
    txt = real.read_text(encoding="utf-8", errors="replace")
    out = ca.rename_lib(txt, "NDP", "NPH")
    assert "!entry.NPH.unit.atoms" in out
    assert "!entry.NDP." not in out
    assert len(out.splitlines()) == len(txt.splitlines())


def test_renaming_mol2_changes_the_resname():
    mol2 = ("@<TRIPOS>ATOM\n"
            "      1 PA         1.0   2.0   3.0 p5     1 NDP1   1.6218\n"
            "@<TRIPOS>SUBSTRUCTURE\n"
            "     1 NDP1        1 TEMP\n")
    out = ca.rename_mol2(mol2, "NDP", "NAP")
    assert "NAP1" in out and "NDP1" not in out


def test_renaming_prep_changes_only_the_unit_declaration():
    prep = ("  0  0  2\n\nNADPH, Total charge -4\nnph.dat\n"
            " NPH  INT     1\n CORR OMIT DU   BEG\n")
    out = ca.rename_prep(prep, "NPH", "XYZ")
    assert " XYZ  INT     1" in out
    assert "nph.dat" in out             # the file name is not touched


def test_frcmod_is_not_renamed(tmp_path):
    """A frcmod holds parameters per atom TYPE: it carries no resname."""
    f = tmp_path / "x.frcmod"
    f.write_text("BOND\nCA-N*  448.0  1.344  NDP\n")
    assert ca.rename_file(f, "NDP", "NPH") is False
    assert "NDP" in f.read_text()


# --------------------------------------------------------------------------- #
# Reusing a cofactor stored under another resname                              #
# --------------------------------------------------------------------------- #
def test_key_distinguishes_charge_force_field_and_atoms():
    k = ParamLibrary.cofactor_key
    base = k(resname="NDP", charge=-4, ff="gaff", n_atoms=74)
    assert base == "ndp-qm4-gaff-n74"
    assert k(resname="NDP", charge=-3, ff="gaff", n_atoms=74) != base
    assert k(resname="NDP", charge=-4, ff="gaff2", n_atoms=74) != base
    assert k(resname="NDP", charge=-4, ff="gaff", n_atoms=75) != base


def _store(lib, key, resname, charge=-4):
    d = lib.root
    off = d / f"{resname}.lib"
    off.write_text(f'!!index array str\n "{resname}"\n'
                   f'!entry.{resname}.unit.atoms table\n')
    mol2 = d / f"{resname}.mol2"
    mol2.write_text("@<TRIPOS>ATOM\n"
                    f"   1 PA  1.0 2.0 3.0 p5  1 {resname}1  0.0\n")
    frc = d / f"{resname}.frcmod"
    frc.write_text("BOND\n")
    return lib.store_cofactor(key, lib=off, frcmod=frc, mol2=mol2,
                              lib_resname=resname, charge=charge)


def test_finds_the_species_stored_under_another_resname(tmp_path):
    """The request: the same cofactor under another name is not re-parameterised."""
    lib = ParamLibrary(tmp_path)
    _store(lib, "ndp-qm4-gaff-n74", "NDP")
    entry, stored = lib.find_cofactor_aliased(resname="NPH", charge=-4,
                                                ff="gaff", n_atoms=74)
    assert entry is not None
    assert stored == "NDP"


def test_exact_key_still_works(tmp_path):
    lib = ParamLibrary(tmp_path)
    _store(lib, "ndp-qm4-gaff-n74", "NDP")
    entry, stored = lib.find_cofactor_aliased(resname="NDP", charge=-4,
                                                ff="gaff", n_atoms=74)
    assert entry is not None and stored == "NDP"


def test_does_not_reuse_across_redox_states(tmp_path):
    """NADP+ (NAP, -3, 73 atoms) must NOT use the NADPH parameters."""
    lib = ParamLibrary(tmp_path)
    _store(lib, "ndp-qm4-gaff-n74", "NDP")
    entry, _ = lib.find_cofactor_aliased(resname="NAP", charge=-3, ff="gaff",
                                         n_atoms=73)
    assert entry is None


def test_does_not_reuse_if_the_atom_count_changes(tmp_path):
    """Same alias but 75 atoms = NADPH with the 2'-phosphate protonated."""
    lib = ParamLibrary(tmp_path)
    _store(lib, "ndp-qm4-gaff-n74", "NDP")
    entry, _ = lib.find_cofactor_aliased(resname="NPH", charge=-4, ff="gaff",
                                         n_atoms=75)
    assert entry is None


def test_does_not_reuse_if_the_force_field_changes(tmp_path):
    lib = ParamLibrary(tmp_path)
    _store(lib, "ndp-qm4-gaff-n74", "NDP")
    entry, _ = lib.find_cofactor_aliased(resname="NPH", charge=-4, ff="gaff2",
                                         n_atoms=74)
    assert entry is None


def test_restore_cofactor_adjusts_the_resname(tmp_path):
    """The package stored as NDP must be usable as NPH."""
    from molechestra.s06_param import _restore_cofactor
    src = tmp_path / "stored"
    src.mkdir()
    (src / "NDP.lib").write_text('!!index array str\n "NDP"\n'
                                 '!entry.NDP.unit.atoms table\n')
    (src / "NDP.mol2").write_text("@<TRIPOS>ATOM\n"
                                  "   1 PA  1.0 2.0 3.0 p5  1 NDP1  0.0\n")
    entry = {"resolved": {"lib": str(src / "NDP.lib"),
                          "mol2": str(src / "NDP.mol2")},
             "lib_resname": "NDP"}
    lib_dst = tmp_path / "NPH.lib"
    mol2_dst = tmp_path / "NPH.mol2"
    ok = _restore_cofactor(entry, mol2=mol2_dst,
                           frcmod=tmp_path / "NPH.frcmod", lib=lib_dst,
                           stored_resname="NDP", target_resname="NPH")
    assert ok is True
    assert "!entry.NPH.unit.atoms" in lib_dst.read_text()
    assert "NPH1" in mol2_dst.read_text()


def test_restore_cofactor_without_renaming_copies_as_is(tmp_path):
    from molechestra.s06_param import _restore_cofactor
    src = tmp_path / "g"
    src.mkdir()
    (src / "NDP.lib").write_text('!entry.NDP.unit.atoms table\n')
    entry = {"resolved": {"lib": str(src / "NDP.lib")}, "lib_resname": "NDP"}
    dst = tmp_path / "NDP2.lib"
    assert _restore_cofactor(entry, mol2=tmp_path / "a.mol2",
                             frcmod=tmp_path / "a.frcmod", lib=dst,
                             stored_resname="NDP",
                             target_resname="NDP") is True
    assert "!entry.NDP.unit.atoms" in dst.read_text()


# --------------------------------------------------------------------------- #
# Published parameters shipped with molechestra                                     #
# --------------------------------------------------------------------------- #
def test_ryde_parameters_are_really_there():
    """They stopped being placeholders on 2026-09-11."""
    pks = {p["name"]: p for p in published_packages()}
    assert "nadph-ryde" in pks
    p = pks["nadph-ryde"]
    assert p["lib_resname"] == "NPH"
    assert p["charge"] == -4
    assert p["n_atoms"] == 74       # exactly the species molechestra generates
    assert p["recommended"] is True
    assert Path(p["resolved"]["prep"]).exists()
    assert Path(p["resolved"]["frcmod"]).exists()


def test_ryde_prep_is_not_a_placeholder():
    p = next(x for x in published_packages() if x["name"] == "nadph-ryde")
    txt = Path(p["resolved"]["prep"]).read_text(errors="replace")
    assert "PLACEHOLDER" not in txt.upper()
    assert "NPH  INT" in txt
    assert "Ryde" in txt


def test_ryde_prep_has_74_atoms_and_charge_minus_4():
    """Verified by counting, not by reading the header: that is what guarantees
    it is a drop-in replacement for our 'ndp-qm4-gaff-n74'."""
    import re
    p = next(x for x in published_packages() if x["name"] == "nadph-ryde")
    txt = Path(p["resolved"]["prep"]).read_text(errors="replace")
    i = txt.index(" NPH  INT")
    j = txt.find("  INT", i + 10)
    seg = txt[i:j if j > 0 else len(txt)]
    rows = re.findall(
        r"(?m)^\s*\d+\s+(\S+)\s+\S+\s+[MESB3]\s+.*?(-?\.?\d[\d.]*|-?\d*\.\d+)\s*$",
        seg)
    atoms = [(n, float(q)) for n, q in rows if not n.startswith("DUMM")]
    assert len(atoms) == 74
    assert abs(sum(q for _n, q in atoms) - (-4.0)) < 1e-3


def test_all_four_ryde_sets_are_present():
    names = {p["name"] for p in published_packages()}
    assert {"nadph-ryde", "nadp-ryde", "nadh-ryde",
            "nad-ryde"} <= names


def test_every_published_package_carries_its_citation():
    for p in published_packages():
        assert p["citation"], p["name"]
        assert p["note"], p["name"]


def test_all_published_files_exist():
    for p in published_packages():
        for kind, path in p["resolved"].items():
            assert Path(path).exists(), (p["name"], kind)


def test_published_cofactor_is_resolved_with_the_flag():
    """--cofactor nadph-ryde must fill in the flags without registering anything."""
    import argparse

    from molechestra.paramcache import resolve_cofactor_args
    a = argparse.Namespace(cofactor="nadph-ryde", params_dir=None,
                           cofactor_prep=None, cofactor_lib=None,
                           cofactor_frcmod=None, cofactor_map=None,
                           cofactor_lib_resname=None, cof_reactive=None)
    resolve_cofactor_args(a)
    assert a.cofactor_prep and a.cofactor_prep.endswith("nadph.prep")
    assert a.cofactor_frcmod and a.cofactor_frcmod.endswith("nad.frcmod")
    assert a.cofactor_lib_resname == "NPH"
    assert a.cof_reactive == "C4N"


def test_command_line_beats_the_published_package():
    import argparse

    from molechestra.paramcache import resolve_cofactor_args
    a = argparse.Namespace(cofactor="nadph-ryde", params_dir=None,
                           cofactor_prep=None, cofactor_lib=None,
                           cofactor_frcmod=None, cofactor_map=None,
                           cofactor_lib_resname="NP3",   # the -3 variant
                           cof_reactive=None)
    resolve_cofactor_args(a)
    assert a.cofactor_lib_resname == "NP3"


def test_gready_set_is_marked_unusable():
    """Non-integer charges (-2.91): the system would not be neutral."""
    p = next(x for x in published_packages() if x["name"] == "nadph-gready")
    assert p["usable"] is False
    assert p["recommended"] is False


def test_reduced_fadh_cannot_pass_as_oxidised_fad():
    """The unit is called 'FAD' but it has 85 atoms and charge -1; the oxidised
    FAD of 3ZDN has 84 and -2. The atom count in the key is what prevents it."""
    p = next(x for x in published_packages(include_retired=True)
             if x["name"] == "fadh-stuchebrukhov")
    assert p["n_atoms"] == 85 and p["charge"] == -1
    ours = ParamLibrary.cofactor_key(resname="FAD", charge=-2, ff="gaff",
                                        n_atoms=84)
    theirs = ParamLibrary.cofactor_key(resname="FAD", charge=-1, ff="gaff",
                                     n_atoms=85)
    assert ours != theirs


def test_retired_fadh_is_neither_offered_nor_used(tmp_path):
    """F119: the FADH-.lib charges add up to -0.997 but the chemistry (2 phosphates
    + deprotonated N1) gives -3; it stays retired until verified. It does not
    appear in the listings and asking for it with --cofactor aborts saying why."""
    from molechestra.errors import StageError
    assert "fadh-stuchebrukhov" not in {p["name"] for p in published_packages()}
    lib = ParamLibrary(tmp_path)
    assert "fadh-stuchebrukhov" not in {c.get("name")
                                        for c in lib.list_cofactors()}
    with pytest.raises(StageError, match="(?i)withdrawn"):
        lib.find_cofactor("fadh-stuchebrukhov")
    # the files stay in the repo so it can be verified
    p = next(x for x in published_packages(include_retired=True)
             if x["name"] == "fadh-stuchebrukhov")
    assert p["withdrawn"] and Path(p["resolved"]["lib"]).exists()


def test_published_fadh_has_the_defect_in_the_flavin_not_the_phosphates():
    """F119, review against the source (2026-11-12): the Bryce database entry
    declares neither total charge nor protonation, and the .lib archived there is
    identical to the one in the repo. The species is fixed by the topology: no H
    on the phosphates, flavin N1 without H and N3/N5 with H (anionic reduced
    FADH-, -3). The pyrophosphate carries its -2 and the adenosine is neutral;
    the extra +2 sit in the flavin half (isoalloxazine + ribitol add up to +1.07
    instead of -1). As long as the file is this one, the package stays retired."""
    from molechestra.modres_param import lib_charges
    p = next(x for x in published_packages(include_retired=True)
             if x["name"] == "fadh-stuchebrukhov")
    q = lib_charges(Path(p["resolved"]["lib"]), "FAD")
    assert len(q) == 85
    pyrophosphate = ["PA", "O1A1", "O2A1", "O5'1", "O3P", "P", "O1P", "O2P", "O5"]
    flavin = ["N", "C", "O", "N1", "C1", "O1", "C4A", "N2", "C5A", "C2", "C3",
               "C7M", "C4", "C8M", "C5", "C9A", "N3", "C6",
               "H14", "H15", "H16", "H17", "H18", "H19", "H20", "H21", "H22",
               "H23",
               "C7", "C8", "O2", "C9", "O3", "C10", "O4", "C11",
               "H24", "H25", "H26", "H27", "H28", "H29", "H30", "H31", "H32",
               "H33"]
    assert sum(q.values()) == pytest.approx(-0.997, abs=1e-3)
    assert sum(q[a] for a in pyrophosphate) == pytest.approx(-2.077, abs=1e-3)
    assert sum(q[a] for a in flavin) == pytest.approx(1.070, abs=1e-3)
    assert p["withdrawn"]


def test_walker_swapped_names_are_documented():
    """NADH.lib defines the unit 'NAD' and NAD+.lib defines 'NDP': the reverse of
    the PDB codes. If this is not noted, it is a silent error."""
    pks = {p["name"]: p for p in published_packages()}
    assert pks["nadh-walker"]["lib_resname"] == "NAD"
    assert pks["nadh-walker"]["n_atoms"] == 71       # it is NADH
    assert pks["nad-walker"]["lib_resname"] == "NDP"
    assert pks["nad-walker"]["n_atoms"] == 70        # it is NAD+
    for n in ("nadh-walker", "nad-walker"):
        assert "TRAP" in pks[n]["note"]


def test_published_readme_exists():
    """That is where the level of theory and the comparison with AM1-BCC live."""
    from molechestra.paramcache import PUBLISHED
    readme = PUBLISHED / "README.md"
    assert readme.exists()
    txt = readme.read_text(encoding="utf-8")
    assert "RESP" in txt and "AM1-BCC" in txt
    assert "amber.manchester.ac.uk" in txt


def test_published_packages_appear_in_params_list():
    lib = ParamLibrary()
    names = {c.get("name") for c in lib.list_cofactors()}
    assert "nadph-ryde" in names


def test_name_table_can_be_listed():
    rows = ca.list_all()
    assert len(rows) == len(ca.SPECIES)
    assert any(f["codigo"] == "NDP" for f in rows)


def test_cli_has_the_name_listing():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["params", "--list", "--cofactor-names"])
    assert a.cofactor_names is True
