"""--metal-site-params: a metal site with parameters the user provides
(metal_external.py). Synthetic fixture: a tiny "heme" (Fe + 2 N) made of two
HETATM groups and a Cys that binds the Fe through SG; the numbers of the
.mol2/.frcmod are placeholders for the mechanics, not parameters.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from molechestra import metal_external as mx
from molechestra import mol2io, pdbio
from molechestra.errors import PreflightError, StageError


@pytest.fixture(autouse=True)
def _type_elements(monkeypatch):
    """The elements come from the AmberTools leaprc files; here, those of the
    fixture's types."""
    monkeypatch.setattr(mx, "type_elements", lambda m: {
        "fe": "FE", "oa": "O", "nc": "N", "hc": "H", "cc": "C", "N": "N",
        "CT": "C", "C": "C", "O": "O", "SH": "S"})


def _atoms():
    out = []

    def add(rec, name, rn, ch, rs, x, el):
        out.append(pdbio.Atom(rec, len(out) + 1, name, rn, ch, rs, x, 0.0, 0.0,
                              el))
    for name, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"),
                     ("CB", "C"), ("SG", "S")):
        add("ATOM", name, "CYS", "A", 357, float(len(out)), el)
    add("HETATM", "FE", "HEM", "A", 417, 10.0, "FE")
    add("HETATM", "NA", "HEM", "A", 417, 11.0, "N")
    add("HETATM", "O1", "OXY", "A", 418, 12.0, "O")
    return out


def _mol2(path: Path, rows, name):
    mol2io.write(path, [{"id": i, "name": n, "x": 0.0, "y": 0.0, "z": 0.0,
                         "type": t, "charge": q}
                        for i, (n, t, q) in enumerate(rows, 1)], [], name)


def _dir(tmp_path, gaff="gaff2", charge=-1, hem_extra=()):
    d = tmp_path / "params"
    d.mkdir()
    _mol2(d / "HEM.mol2", [("FE", "fe", 0.5), ("NA", "nc", -0.5),
                           ("O1", "oa", -0.6), ("HX", "hc", 0.1),
                           *hem_extra], "HEM")
    _mol2(d / "CYP.mol2", [("N", "N", -0.4), ("CA", "CT", 0.0),
                           ("C", "C", 0.6), ("O", "O", -0.6),
                           ("CB", "CT", 0.0), ("SG", "SH", -0.1)], "CYP")
    (d / "X.frcmod").write_text("remark\nMASS\nfe 55.85\n\nBOND\n"
                                "fe-nc  100.0  2.000\nfe-SH   80.0  2.660\n"
                                "\nANGLE\n\nDIHE\n\nIMPROPER\n\nNONBON\n"
                                "  fe  1.20  0.05\n\n")
    (d / "site.json").write_text(json.dumps({
        "name": "test-site", "citation": "Author A. J Test 1 (2000) 1",
        "doi": "10.0000/test", "state": "test", "charge": charge,
        "gaff": gaff, "frcmod": ["X.frcmod"],
        "atom_types": [["fe", "Fe", "sp3"], ["oa", "O", "sp2"]],
        "units": [{"unit": "HEM", "mol2": "HEM.mol2",
                   "from": ["A:417", "A:418"]},
                  {"unit": "CYP", "mol2": "CYP.mol2", "residue": "A:357"}],
        "bonds": [["CYP@SG", "HEM@FE"]]}))
    return d


def test_builds_the_site_against_the_crystal(tmp_path):
    m = mx.load(_dir(tmp_path))
    site, consume = mx.build_site(m, _atoms())
    d = site.to_dict()
    assert d["paquete"] == "externo" and d["carga"] == -1
    assert [r["resname"] for r in d["residuos"]] == ["HEM"]
    assert {a["name"] for a in d["residuos"][0]["atoms"]} == {"FE", "NA", "O1"}
    assert sorted(tuple(c) for c in consume) == [("A", 417, "", "HEM"),
                                                ("A", 418, "", "OXY")]
    lig = d["ligandos"][0]
    assert (lig["resseq"], lig["unidad"], lig["atom"], lig["metal_atom"],
            lig["clase"]) == (357, "CYP", "SG", "FE", "C")


def test_heavy_atom_mismatch_stops(tmp_path):
    m = mx.load(_dir(tmp_path, hem_extra=[("C1A", "cc", 0.0)]))
    with pytest.raises(StageError, match="Only in the .mol2: \\['C1A'\\]"):
        mx.build_site(m, _atoms())


def test_charge_must_match_the_declared_state(tmp_path):
    m = mx.load(_dir(tmp_path, charge=0))
    with pytest.raises(StageError, match="add up to -1.0000"):
        mx.build_site(m, _atoms())


def test_manifest_is_required(tmp_path):
    with pytest.raises(PreflightError, match="site.json"):
        mx.load(tmp_path)


def test_install_gaff2_copies_and_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(mx, "gaff2_types", lambda: {"nc", "hc"})
    m = mx.load(_dir(tmp_path))
    spec = mx.install(m, tmp_path / "work")
    dest = Path(spec["dir"])
    assert (dest / "HEM.mol2").exists() and (dest / "site.json").exists()
    assert spec["sha256"]["HEM.mol2"] == mx.sha256(
        tmp_path / "params" / "HEM.mol2")
    assert spec["aminoacidos"] == ["CYP"] and spec["frcmod"] == ["X.frcmod"]
    assert ["fe", "Fe", "sp3"] in spec["tipos"]


def test_install_stops_on_a_type_without_element(tmp_path, monkeypatch):
    monkeypatch.setattr(mx, "gaff2_types", lambda: {"nc"})     # no 'hc'
    m = mx.load(_dir(tmp_path))
    with pytest.raises(StageError, match="hc"):
        mx.install(m, tmp_path / "work")


MINI_GAFF = """AMBER General Force Field (test fixture, Version 0)
c3 12.01         0.878               Sp3 C
hc 1.008         0.135               H on aliphatic C
nc 14.01         0.530               Sp2 N
ca 12.01         0.360               aromatic C

hc  nc
c3-hc  337.3    1.092       test
c3-nc  300.0    1.470       test
ca-ca  478.4    1.387       test

c3-nc-c3   63.0     110.0    test
hc-c3-nc   49.0     109.0    test
ca-ca-ca   67.2     119.97   test

X -c3-nc-X    6    1.200       180.000           2.000
hc-c3-nc-c3   1    0.100         0.000          -3.000
hc-c3-nc-c3   1    0.200         0.000           1.000
X -ca-ca-X    4   14.500       180.000           2.000

X -X -nc-X          1.1          180.0         2.0
X -X -ca-ha         1.1          180.0         2.0


MOD4      RE
  c3          1.9080  0.1094
  hc          1.4870  0.0157
  nc          1.8240  0.1700
  ca          1.9080  0.0860

END
"""


def _mini_amber(tmp_path, monkeypatch):
    root = tmp_path / "amber"
    (root / "parm").mkdir(parents=True)
    (root / "cmd").mkdir()
    (root / "parm" / "gaff.dat").write_text(MINI_GAFF)
    (root / "cmd" / "leaprc.gaff").write_text(
        'addAtomTypes {\n\t{ "c3" "C" "sp3" }\n\t{ "hc" "H" "sp3" }\n'
        '\t{ "nc" "N" "sp2" }\n\t{ "ca" "C" "sp2" }\n}\n')
    (root / "cmd" / "leaprc.gaff2").write_text(
        'addAtomTypes {\n\t{ "c3" "C" "sp3" }\n}\n')
    (root / "cmd" / "leaprc.lipid21").write_text(
        'addAtomTypes {\n\t{ "hG" "H" "sp3" }\n}\n')
    monkeypatch.setattr(mx, "_amber_dat", lambda name: root / name)


def test_gaff1_terms_are_gaff_dat_itself(tmp_path, monkeypatch):
    """Review of 2026-11-23: no parmchk2 analogies; every gaff.dat line whose
    types are all in the site (wildcards included), renamed."""
    _mini_amber(tmp_path, monkeypatch)
    ren = mx.rename_map({"c3", "hc", "nc"}, mx._taken_types())
    text, version = mx.gaff1_terms({"c3", "hc", "nc"}, ren)
    assert version.endswith("(test fixture, Version 0)")
    c3, hc, nc = ren["c3"], ren["hc"], ren["nc"]
    assert hc == "hI"          # hG, hH taken (4ZF6 package, lipid21 fixture)
    assert f"{c3}-{hc}  337.3" in text and f"{c3}-{nc}  300.0" in text
    assert f"X -{c3}-{nc}-X    6    1.200" in text
    # the two terms of a multi-term torsion, in order
    multi = [x for x in text.splitlines()
             if x.startswith(f"{hc}-{c3}-{nc}-{c3}")]
    assert [x.split()[-1] for x in multi] == ["-3.000", "1.000"]
    assert f"X -X -{nc}-X" in text           # improper with wildcards
    assert f"  {nc}          1.8240  0.1700" in text      # NONBON renamed
    assert "ca" not in text.split("\n", 1)[1].replace("Version", "")


def test_rename_frcmod_handles_indented_nonbon():
    out = mx._rename_frcmod("NONBON\n  c3          1.9080  0.1094\n",
                            {"c3": "cH"})
    assert "  cH          1.9080  0.1094" in out


def test_rename_map_skips_taken_names():
    assert mx.rename_map({"c", "c3"}, {"cG", "cH"}) == {"c": "cI", "c3": "cJ"}


def test_install_gaff1(tmp_path, monkeypatch):
    _mini_amber(tmp_path, monkeypatch)
    monkeypatch.setattr(mx, "gaff1_types", lambda: {
        "nc": ("N", "sp2"), "hc": ("H", "sp3")})
    m = mx.load(_dir(tmp_path, gaff="gaff"))
    spec = mx.install(m, tmp_path / "work")
    dest = Path(spec["dir"])
    types = {a["type"] for a in mol2io.read(dest / "HEM.mol2")[0]}
    assert "nc" not in types and "hc" not in types and "fe" in types
    assert spec["frcmod"] == ["gaff1_terms.frcmod", "X.frcmod"]
    assert "fe-nc" not in (dest / "X.frcmod").read_text()
    assert spec["gaff1"].endswith("Version 0)")


def test_ff_only_terms_in_the_user_frcmod_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(mx, "gaff2_types", lambda: {"nc", "hc"})
    d = _dir(tmp_path)
    f = d / "X.frcmod"
    f.write_text(f.read_text().replace("fe-SH   80.0  2.660\n",
                                       "fe-SH   80.0  2.660\nC -O   570.0  1.229\n"))
    m = mx.load(d)
    with pytest.raises(StageError, match="WHOLE protein"):
        mx.install(m, tmp_path / "work")


def test_rename_map_keeps_first_letter_and_order():
    assert mx.rename_map({"c3", "c", "cc", "ha", "hc"}) == {
        "c": "cG", "c3": "cH", "cc": "cI", "ha": "hG", "hc": "hH"}


def test_detect_skips_the_groups_of_the_external_site(tmp_path):
    from molechestra import metalsites as ms
    sites, _ = ms.detect(_atoms(), keep_ions=False, zn_water=None,
                         exclude_keys={("A", 417, "", "HEM"),
                                       ("A", 418, "", "OXY")})
    assert sites == []


def test_methods_cites_and_hashes(tmp_path):
    from molechestra.methods import Data, _text
    site = {"paquete": "externo", "descripcion": "test-site (test; "
            "parameters provided by the user)",
            "externo": {"cita": "Author A. J Test 1 (2000) 1",
                        "doi": "10.0000/test", "sha256": {"HEM.mol2": "abc"}}}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {}}
    en = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    assert "provided by the user and not distributed with molechestra" in en
    assert "doi:10.0000/test" in en and "HEM.mol2 sha256 abc" in en
    es = " ".join(_text(Data(tmp_path, state, "es"), "es")[0])
    assert "aportados por el usuario" in es


def test_tleap_loads_the_external_package(tmp_path, monkeypatch):
    from molechestra import metalsites as ms
    monkeypatch.setattr(mx, "gaff2_types", lambda: {"nc", "hc"})
    m = mx.load(_dir(tmp_path))
    site, _ = mx.build_site(m, _atoms())
    site.external = mx.install(m, tmp_path / "work")
    lines = ms.tleap_lines([site.to_dict()], lambda f: Path(f).name)
    assert 'addAtomTypes { { "fe" "Fe" "sp3" }' in lines[0]
    assert "HEM = loadmol2 HEM.mol2" in lines
    assert "set CYP head CYP.1.N" in lines
    assert "loadamberparams X.frcmod" in lines
    # separate numbers the site residues (chain M, 9001...)
    site.residues[0].update(chain="M", resseq=9001, icode="")
    b = ms.bonds_of([site.to_dict()])[0]
    assert (b["a"]["resname"], b["a"]["atom"], b["b"]["resname"],
            b["b"]["atom"]) == ("HEM", "FE", "CYP", "SG")


# --------------------------------------------------------------------------- #
# The element of every heavy atom, not only its name                          #
# --------------------------------------------------------------------------- #
def _elements(monkeypatch):
    monkeypatch.setattr(mx, "type_elements", lambda m: {
        "fe": "FE", "oa": "O", "nc": "N", "hc": "H", "N": "N", "CT": "C",
        "C": "C", "O": "O", "SH": "S"})


def test_element_mismatch_stops(tmp_path, monkeypatch):
    _elements(monkeypatch)
    m = mx.load(_dir(tmp_path))
    ats = _atoms()
    next(a for a in ats if a.name == "NA").element = "C"      # same name
    with pytest.raises(StageError, match="NA: .mol2 N, crystal C"):
        mx.build_site(m, ats)


def test_element_check_passes_when_they_match(tmp_path, monkeypatch):
    _elements(monkeypatch)
    m = mx.load(_dir(tmp_path))
    site, _ = mx.build_site(m, _atoms())
    assert site.package == "externo"


def test_methods_says_the_backbone_without_ff14sb_corrections(tmp_path):
    from molechestra.methods import Data, _text
    site = {"paquete": "externo", "descripcion": "s",
            "externo": {"cita": "A", "sha256": {}, "ca_no_cx": ["CYP"],
                        "gaff1": "gaff.dat v"}}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {}}
    en = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    es = " ".join(_text(Data(tmp_path, state, "es"), "es")[0])
    assert "backbone of CYP keeps the authors' types (CA CT)" in en
    assert "esqueleto de CYP usa los tipos de los autores (CA CT)" in es
    assert "gaff.dat v" in en


def test_install_lists_residue_units_without_cx(tmp_path, monkeypatch):
    monkeypatch.setattr(mx, "gaff2_types", lambda: {"nc", "hc"})
    spec = mx.install(mx.load(_dir(tmp_path)), tmp_path / "work")
    assert spec["ca_no_cx"] == ["CYP"]
