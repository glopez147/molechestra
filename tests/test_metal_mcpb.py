"""--metal-sites mcpb: generic site, MCPB input and translation of its output.

The real run (MCPB.py + Psi4 on 5CPA) is in ANALISIS.md; here goes everything
that can be tested without AmberTools or Psi4.
"""
from __future__ import annotations

import json
import math

import pytest

from molechestra import metal_mcpb, pdbio
from molechestra import metalsites as ms
from molechestra.errors import StageError


def _at(record, name, resname, chain, resseq, x, y, z, el=None):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


def _cpa():
    """Zn of carboxypeptidase A (5CPA): His69 ND1, bidentate Glu72, His196 ND1
    and a water. ZAFF does not cover it (bidentate)."""
    return [_at("HETATM", "ZN", "ZN", "A", 308, 0, 0, 0, "ZN"),
            _at("ATOM", "ND1", "HIS", "A", 69, 2.13, 0, 0),
            _at("ATOM", "OE1", "GLU", "A", 72, 0, 2.18, 0),
            _at("ATOM", "OE2", "GLU", "A", 72, 0.8, 2.15, 0.6),
            _at("ATOM", "ND1", "HIS", "A", 196, 0, 0, 2.07),
            _at("HETATM", "O", "HOH", "A", 571, -2.05, 0, 0),
            _at("HETATM", "O", "HOH", "A", 580, -2.9, 0, 0)]   # 2.9 A: outside


def test_without_mcpb_the_bidentate_site_is_not_built():
    sites, warnings = ms.detect(_cpa(), keep_ions=False, zn_water=None)
    assert sites == [] and "bidentate" in warnings[0]


def test_with_mcpb_the_first_shell_is_recorded():
    (s,), warnings = ms.detect(_cpa(), keep_ions=False, zn_water=None,
                               mcpb=True)
    assert s.package == "mcpb" and warnings == []
    classes = sorted(l["clase"] for l in s.ligands)
    assert classes == ["E", "E", "HE", "HE", "W"]
    assert all(l["unidad"] is None for l in s.ligands)
    assert [r["resname"] for r in s.residues] == ["ZN", "WAT"]   # 1 agua
    assert s.residues[0]["carga_metal"] == 2
    assert s.residues[0]["multiplicidad"] == 1
    # it generates no bonds or tleap lines of its own: MCPB does that
    assert ms.bonds_of([s.to_dict()]) == []
    assert ms.tleap_lines([s.to_dict()], lambda f: f) == []


def test_transition_metal_requires_charge_and_spin():
    ats = [_at("HETATM", "FE", "FE", "A", 300, 0, 0, 0, "FE"),
           _at("ATOM", "NE2", "HIS", "A", 10, 2.1, 0, 0)]
    with pytest.raises(StageError) as e:
        ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True)
    assert "--metal-charge" in str(e.value) and "FE" in str(e.value)
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                          charges={"FE": 2}, spins={"FE": 5})
    assert s.residues[0]["multiplicidad"] == 5


def test_the_requested_cofactor_is_not_touched():
    ats = [_at("HETATM", "MG", "MG", "A", 300, 0, 0, 0, "MG"),
           _at("ATOM", "OD1", "ASP", "A", 10, 2.1, 0, 0)]
    assert ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                       exclude={"MG"}) == ([], [])


def test_parse_per_element():
    assert ms.parse_per_element("fe=3, Cu=2", "--x") == {"FE": 3, "CU": 2}
    with pytest.raises(StageError):
        ms.parse_per_element("FE:3", "--x")


def test_water_hs_point_away_from_the_metal():
    o = {"x": 2.0, "y": 0.0, "z": 0.0}
    m = {"x": 0.0, "y": 0.0, "z": 0.0}
    hs = metal_mcpb._water_with_h(o, m)
    for h in hs:
        d_oh = math.dist([h[k] for k in "xyz"], [o[k] for k in "xyz"])
        assert d_oh == pytest.approx(0.9572, abs=1e-4)
        assert math.dist([h[k] for k in "xyz"], [0, 0, 0]) > 2.0   # away from the Zn
    v1 = [hs[0][k] - o[k] for k in "xyz"]
    v2 = [hs[1][k] - o[k] for k in "xyz"]
    cos = sum(a * b for a, b in zip(v1, v2)) / 0.9572 ** 2
    assert math.degrees(math.acos(cos)) == pytest.approx(104.52, abs=0.01)


def test_site_water_goes_in_naa_mol2files(tmp_path):
    """5CPA: MCPB aborts with 'WAT is required in naa_mol2files' if the site
    has a water and is not given its mol2."""
    t = metal_mcpb.input_text([10], ["ZN.mol2"], ["WAT.mol2"], "ff14SB",
                                 "TIP3P", 1)
    assert "naa_mol2files WAT.mol2\n" in t
    assert "naa_mol2files" not in metal_mcpb.input_text(
        [10], ["ZN.mol2"], [], "ff14SB", "TIP3P", 1)
    metal_mcpb._mol2_water(tmp_path / "WAT.mol2")
    ats = [l.split() for l in (tmp_path / "WAT.mol2").read_text().split(
        "@<TRIPOS>ATOM\n")[1].split("@<TRIPOS>BOND")[0].splitlines()]
    assert [(a[1], a[5], a[7]) for a in ats] == [("O", "OW", "WAT"),
                                                  ("H1", "HW", "WAT"),
                                                  ("H2", "HW", "WAT")]
    assert sum(float(a[8]) for a in ats) == pytest.approx(0.0, abs=1e-6)
    o, h1, h2 = ([float(x) for x in a[2:5]] for a in ats)
    for h in (h1, h2):
        assert math.dist(o, h) == pytest.approx(0.9572, abs=1e-3)


TLEAP_IN = """source leaprc.protein.ff14SB
source leaprc.gaff
source leaprc.water.tip3p
addAtomTypes {
        { "M1"  "Zn" "sp3" }
        { "Y1"  "N" "sp3" }
}
HE1 = loadmol2 HE1.mol2
GU1 = loadmol2 GU1.mol2
ZN1 = loadmol2 ZN1.mol2
loadamberparams frcmod.ionslm_126_tip3p
loadamberparams SITE_mcpbpy.frcmod
mol = loadpdb SITE_mcpbpy.pdb
bond mol.2.ND1 mol.5.ZN
bond mol.4.OE1 mol.5.ZN
bond mol.5.ZN mol.6.O
bond mol.1.C mol.2.N
bond mol.2.C mol.3.N
savepdb mol SITE_dry.pdb
quit
"""


def _pdb(path, residue_specs):
    lines, s = [], 0
    for rs, rn, atoms in residue_specs:
        for name, el in atoms:
            s += 1
            lines.append(pdbio.format_atom(
                _at("ATOM", name, rn, "A", rs, float(s), 0.0, 0.0, el),
                serial=s))
    path.write_text("\n".join(lines) + "\nEND\n")


def test_translate_what_mcpb_leaves(tmp_path):
    (tmp_path / "SITE_tleap.in").write_text(TLEAP_IN)
    (tmp_path / "SITE_mcpbpy.frcmod").write_text("x\n")
    _pdb(tmp_path / "SITE_mcpbpy.pdb", [
        (1, "ALA", [("C", "C")]), (2, "HE1", [("ND1", "N"), ("N", "N")]),
        (3, "GLY", [("N", "N")]), (4, "GU1", [("OE1", "O")]),
        (5, "ZN1", [("ZN", "ZN")]), (6, "WT1", [("O", "O"), ("H1", "H")])])
    mapping = {"proteina": {1: {"chain": "A", "resseq": 68, "icode": "",
                             "resname": "ALA"},
                         2: {"chain": "A", "resseq": 69, "icode": "",
                             "resname": "HIE"},
                         3: {"chain": "A", "resseq": 70, "icode": "",
                             "resname": "GLY"},
                         4: {"chain": "A", "resseq": 72, "icode": "",
                             "resname": "GLU"}},
            "extra": {5: {"sitio": 0, "residuo": 0},
                      6: {"sitio": 0, "residuo": 1}}}
    sites = [{"residuos": [{"chain": "M", "resseq": 9001},
                            {"chain": "M", "resseq": 9002}]}]
    d = metal_mcpb.translate(tmp_path, mapping, sites)
    assert {(u["resseq"], u["unidad"]) for u in d["unidades"]} == \
        {(69, "HE1"), (72, "GU1")}
    assert [(e["resseq"], e["resname"]) for e in d["extra"]] == \
        [(9001, "ZN1"), (9002, "WT1")]
    assert d["frcmod"] == ["mcpb/SITE_mcpbpy.frcmod"]   # without the ions one
    assert ["M1", "Zn", "sp3"] in d["tipos"]
    b = {(x["a"]["resname"], x["a"]["atom"], x["b"]["resname"], x["b"]["atom"])
         for x in d["bonds"]}
    assert ("HE1", "ND1", "ZN1", "ZN") in b
    assert ("ALA", "C", "HE1", "N") in b        # the peptide bond MCPB declares
    assert ("ZN1", "ZN", "WT1", "O") in b
    lines = metal_mcpb.tleap_lines(d, lambda f: f.split("/")[-1])
    assert lines[0].startswith("addAtomTypes")
    assert "HE1 = loadmol2 HE1.mol2" in lines
    assert lines[-1] == "loadamberparams SITE_mcpbpy.frcmod"
    json.dumps(d)                               # serialisable


def test_mcpb_metals_chooses_what_goes_to_mcpb_and_keep_ions_the_rest():
    """Thermolysin: the catalytic Zn bonded (MCPB) and the structural Ca not
    bonded. Without --mcpb-metals, --keep-ions sent EVERYTHING to non-bonded."""
    ats = _cpa() + [_at("HETATM", "CA", "CA", "A", 401, 20, 20, 20, "CA"),
                    _at("ATOM", "OD1", "ASP", "A", 138, 22.3, 20, 20)]
    sites, _ = ms.detect(ats, keep_ions=True, zn_water=None, mcpb=True)
    assert sites == []                       # --keep-ions alone: everything non-bonded
    sites, _ = ms.detect(ats, keep_ions=True, zn_water=None, mcpb=True,
                            mcpb_elements={"ZN"})
    assert [s.residues[0]["resname"] for s in sites] == ["ZN"]


def test_translate_sets_aside_the_disulfides_mcpb_declares_outside_the_site(
        tmp_path):
    """F89: MCPB puts ALL the protein S-S in its tleap.in (5CPA: Cys138-Cys161).
    They are not part of the site: molechestra already declares them (F56) and as
    an 'mcpb' bond the --mcpb-reuse-similar template cannot describe them, so
    the 5CPA site never became transferable."""
    from molechestra.errors import StageError
    (tmp_path / "SITE_tleap.in").write_text(TLEAP_IN.replace(
        "bond mol.2.ND1", "bond mol.7.SG mol.8.SG\nbond mol.2.ND1"))
    (tmp_path / "SITE_mcpbpy.frcmod").write_text("x\n")
    _pdb(tmp_path / "SITE_mcpbpy.pdb", [
        (1, "ALA", [("C", "C")]), (2, "HE1", [("ND1", "N"), ("N", "N")]),
        (3, "GLY", [("N", "N")]), (4, "GU1", [("OE1", "O")]),
        (5, "ZN1", [("ZN", "ZN")]), (6, "WT1", [("O", "O"), ("H1", "H")]),
        (7, "CYX", [("SG", "S")]), (8, "CYX", [("SG", "S")])])
    res = {1: (68, "ALA"), 2: (69, "HIE"), 3: (70, "GLY"), 4: (72, "GLU"),
           7: (138, "CYX"), 8: (161, "CYX")}
    mapping = {"proteina": {k: {"chain": "A", "resseq": r, "icode": "",
                             "resname": n} for k, (r, n) in res.items()},
            "extra": {5: {"sitio": 0, "residuo": 0},
                      6: {"sitio": 0, "residuo": 1}}}
    sites = [{"residuos": [{"chain": "M", "resseq": 9001},
                            {"chain": "M", "resseq": 9002}]}]
    d = metal_mcpb.translate(tmp_path, mapping, sites)
    assert all(x["a"]["atom"] != "SG" for x in d["bonds"])
    assert [(x["a"]["resseq"], x["b"]["resseq"]) for x in d["ajenos"]] == \
        [(138, 161)]
    ss = [{"tipo": "disulfuro",
           "a": {"chain": "A", "resseq": 161, "icode": "", "atom": "SG"},
           "b": {"chain": "A", "resseq": 138, "icode": "", "atom": "SG"}}]
    metal_mcpb.check_foreign(d["ajenos"], ss)      # already declared: OK
    with pytest.raises(StageError, match="138"):
        metal_mcpb.check_foreign(d["ajenos"], [])  # molechestra did not see it: abort


def test_translate_sets_the_metal_element_if_mcpb_does_not_write_it_f186(
        tmp_path):
    """F186: MCPB's SITE_mcpbpy.pdb (4AZU) has the CU of unit CU1 without an
    element column; `traducir` (today `translate`) copied it empty into
    mcpb_sites.json and complex.pdb came out with an element-less metal
    (whoever guesses from the first letter reads C). The element comes from the
    site molechestra detected, it is not guessed."""
    (tmp_path / "SITE_tleap.in").write_text(TLEAP_IN)
    (tmp_path / "SITE_mcpbpy.frcmod").write_text("x\n")
    _pdb(tmp_path / "SITE_mcpbpy.pdb", [
        (1, "ALA", [("C", "C")]), (2, "HE1", [("ND1", "N"), ("N", "N")]),
        (3, "GLY", [("N", "N")]), (4, "GU1", [("OE1", "O")]),
        (5, "ZN1", [("ZN", "ZN")]), (6, "WT1", [("O", "O"), ("H1", "H")])])
    # as MCPB writes it: no element column on the metal and the water
    lines = (tmp_path / "SITE_mcpbpy.pdb").read_text().splitlines()
    lines = [x[:76].rstrip() if x[17:20] in ("ZN1", "WT1") else x
              for x in lines]
    (tmp_path / "SITE_mcpbpy.pdb").write_text("\n".join(lines) + "\n")
    assert all(a.element == "" for a in pdbio.iter_atoms(
        tmp_path / "SITE_mcpbpy.pdb") if a.resname in ("ZN1", "WT1"))
    mapping = {"proteina": {1: {"chain": "A", "resseq": 68, "icode": "",
                             "resname": "ALA"},
                         2: {"chain": "A", "resseq": 69, "icode": "",
                             "resname": "HIE"},
                         3: {"chain": "A", "resseq": 70, "icode": "",
                             "resname": "GLY"},
                         4: {"chain": "A", "resseq": 72, "icode": "",
                             "resname": "GLU"}},
            "extra": {5: {"sitio": 0, "residuo": 0},
                      6: {"sitio": 0, "residuo": 1}}}
    sites = [{"residuos": [
        {"chain": "M", "resseq": 9001,
         "atoms": [{"name": "ZN", "element": "ZN", "x": 0, "y": 0, "z": 0}]},
        {"chain": "M", "resseq": 9002,
         "atoms": [{"name": "O", "element": "O", "x": 2, "y": 0, "z": 0}]}]}]
    d = metal_mcpb.translate(tmp_path, mapping, sites)
    el = {(e["resname"], a["name"]): a["element"] for e in d["extra"]
          for a in e["atoms"]}
    assert el[("ZN1", "ZN")] == "ZN"
    assert el[("WT1", "O")] == "O"
    assert el[("WT1", "H1")] == "H"
