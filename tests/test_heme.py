"""Bonded heme b (metalsites: the hemo-cys-4zf6 package and the MCPB.py route).

The package is the model from the official MCPB.py tutorial (cytochrome P450 4ZF6)
with the heme GAFF types renamed (cG...oG) so that GAFF2 does not overwrite them.
That the NUMBERS did not change was also checked against the official tutorial
prmtop on the GPU station (tools/heme_metal/: bonds, angles, dihedrals, charges and LJ
identical; see ANALISIS.md).
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import PreflightError, StageError

PQ = ms.METAL_DIR / "hemo-cys-4zf6"
ORIG = PQ / "original"

#: the renaming declared in the tool that generated the package
RENAMING = {"c": "cG", "c2": "cH", "c3": "cI", "cc": "cJ", "cd": "cK",
            "ce": "cL", "cf": "cM", "ha": "hG", "hc": "hH", "o": "oG"}


def _mol2(path: Path) -> list[list[str]]:
    out, inside = [], False
    for l in path.read_text().splitlines():
        if l.startswith("@<TRIPOS>"):
            inside = l.strip() == "@<TRIPOS>ATOM"
            continue
        if inside and l.split():
            out.append(l.split())
    return out


def _sections(frcmod: Path) -> dict[str, list[str]]:
    out, sec = {}, None
    for l in frcmod.read_text().splitlines():
        head = l.strip().split()[0] if l.strip() else ""
        if head in ("MASS", "BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "IMPROPER",
                   "NONB", "NONBON"):
            sec = {"ANGL": "ANGLE", "IMPR": "IMPROPER", "NONB": "NONBON"}.get(
                head, head)
            out.setdefault(sec, [])
            continue
        if sec and l.strip():
            out[sec].append(l)
    return out


def _key(types: list[str]) -> tuple:
    t = tuple(types)
    return min(t, t[::-1])


def _bonded(frcmod: Path, sec: str, n: int, rename: bool) -> dict:
    out = {}
    for l in _sections(frcmod).get(sec, []):
        m = re.match(r"^((?:[A-Za-z0-9* ]{2}-){%d}[A-Za-z0-9* ]{2})(.*)$"
                     % (n - 1), l)
        if not m:
            continue
        ts = [t.strip() for t in m.group(1).split("-")]
        if rename:
            ts = [RENAMING.get(t, t) for t in ts]
        out[_key(ts)] = [float(x) for x in m.group(2).split()[:2]]
    return out


# --------------------------------------------------------------------------- #
# The package                                                                  #
# --------------------------------------------------------------------------- #
def test_hm1_only_changes_the_type_column():
    orig, new = _mol2(ORIG / "HM1.mol2"), _mol2(PQ / "HM1.mol2")
    assert len(orig) == len(new) == 72
    for a, b in zip(orig, new):
        assert a[:5] + a[6:] == b[:5] + b[6:]
        assert b[5] == RENAMING.get(a[5], a[5])
    for f in ("CM1.mol2", "FE1.mol2"):
        assert (PQ / f).read_text() == (ORIG / f).read_text()


def test_site_adds_up_to_minus_two():
    # HM1 (porphyrin 2- and two propionates) + Fe3+ + Cys thiolate
    assert ms.package_charge("hemo-cys-4zf6") == -2


def test_new_types_do_not_exist_in_gaff_gaff2_or_ff14sb():
    from test_metalsites import FF14SB
    new_types = set(RENAMING.values())
    assert not new_types & FF14SB
    # GAFF/GAFF2 only use lower case and digits; ff14SB, upper case
    assert all(t[0].islower() and t[1].isupper() for t in new_types)
    assert {t for t, _, _ in ms.PACKAGES["hemo-cys-4zf6"]["tipos"]} >= new_types


def test_renaming_keeps_the_first_letter_and_the_order():
    """F121: tleap decides whether a bond "has hydrogen" (BONDS_INC_HYDROGEN,
    what SHAKE constrains) by the TYPE and not by the element: with the heme H
    renamed to 'j7'/'j8' the 30 C-H bonds were left without SHAKE (measured on
    the GPU station with the 4ZF6 prmtop). And the alphabetical order between types
    decides the atom order of the impropers."""
    for old, new in RENAMING.items():
        assert new[0] == old[0]
    old_types = sorted(RENAMING)
    assert [RENAMING[v] for v in old_types] == sorted(RENAMING.values())
    elements = {t: e for t, e, _ in ms.PACKAGES["hemo-cys-4zf6"]["tipos"]}
    for new in RENAMING.values():
        assert elements[new][0].lower() == new[0]


def test_no_frcmod_term_is_only_ff14sb_or_gaff():
    """Whatever involves only ff14SB types comes from the system's ff14SB; such
    a term in the frcmod would overwrite the whole protein (the ZAFF failure)."""
    own = set(RENAMING.values()) | {"M1", "Y1", "Y2", "Y3", "Y4", "Y5"}
    for sec, lines in _sections(PQ / "HEMO_4ZF6.frcmod").items():
        for l in lines:
            if sec in ("MASS", "NONBON"):
                ts = [l.split()[0]]
            else:
                ts = [t.strip() for t in re.match(
                    r"^((?:[A-Za-z0-9* ]{2}-){1,3}[A-Za-z0-9* ]{2})", l
                ).group(1).split("-")]
            assert own & set(ts), (sec, l)


def test_each_own_type_has_mass_and_lennard_jones():
    s = _sections(PQ / "HEMO_4ZF6.frcmod")
    mass = {l.split()[0] for l in s["MASS"]}
    lj = {l.split()[0] for l in s["NONBON"]}
    used = {a[5] for f in ("HM1.mol2", "CM1.mol2", "FE1.mol2")
              for a in _mol2(PQ / f)}
    own = {t for t in used if t in set(RENAMING.values())
               or t[0] in "MY"}
    assert own <= mass and own <= lj


@pytest.mark.parametrize("sec,n", [("BOND", 2), ("ANGLE", 3)])
def test_site_terms_have_the_published_values(sec, n):
    """Every bond and angle of the original 4ZF6_mcpbpy.frcmod (Seminario and
    the ones MCPB filled in) is in the package, with the renamed type and the
    SAME value."""
    orig = _bonded(ORIG / "4ZF6_mcpbpy.frcmod", sec, n, rename=True)
    new = _bonded(PQ / "HEMO_4ZF6.frcmod", sec, n, rename=False)
    assert orig
    for k, (fk, r0) in orig.items():
        assert k in new, k
        assert new[k][0] == pytest.approx(fk, abs=1e-6)
        assert new[k][1] == pytest.approx(r0, abs=1e-6)


def test_tleap_lines_load_the_mol2_and_bond_the_cys(tmp_path):
    staged = []
    lines = ms.tleap_lines([{"paquete": "hemo-cys-4zf6"}],
                             lambda f: staged.append(Path(f)) or Path(f).name)
    assert all(f.exists() for f in staged)
    assert "HM1 = loadmol2 HM1.mol2" in lines
    assert "set CM1 head CM1.1.N" in lines and "set CM1 tail CM1.1.C" in lines
    assert lines[-1] == "loadamberparams HEMO_4ZF6.frcmod"
    assert "CM1" in ms.AMINO_ACID_UNITS


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
def _heme_4zf6(extra=()):
    """The site of 4ZF6 itself (coordinates from the tutorial mol2 files): HEM
    with Fe as HETATM and Cys 400 as ATOM."""
    ats = []
    for a in _mol2(ORIG / "HM1.mol2"):
        if a[1].startswith("H"):
            continue
        ats.append(pdbio.Atom("HETATM", 0, a[1], "HEM", "A", 501, float(a[2]),
                              float(a[3]), float(a[4]), a[1][0]))
    fe = _mol2(ORIG / "FE1.mol2")[0]
    ats.append(pdbio.Atom("HETATM", 0, "FE", "HEM", "A", 501, float(fe[2]),
                          float(fe[3]), float(fe[4]), "FE"))
    for a in _mol2(ORIG / "CM1.mol2"):
        if a[1].startswith("H"):
            continue
        ats.append(pdbio.Atom("ATOM", 0, a[1], "CYS", "A", 400, float(a[2]),
                              float(a[3]), float(a[4]), a[1][0]))
    return ats + list(extra), (float(fe[2]), float(fe[3]), float(fe[4]))


def test_hem_without_state_aborts_asking_for_it():
    ats, _ = _heme_4zf6()
    with pytest.raises(StageError, match="--heme-state"):
        ms.detect(ats, keep_ions=False, zn_water=None)


def test_hem_without_state_with_ignore_het_is_dropped_with_a_warning():
    ats, _ = _heme_4zf6()
    sites, warnings = ms.detect(ats, keep_ions=False, zn_water=None,
                                 ignore_het=True)
    assert sites == [] and "heme-state" in warnings[0]


def test_p450_fe3_hs_uses_the_published_package():
    ats, _ = _heme_4zf6()
    (s,), warnings = ms.detect(ats, keep_ions=False, zn_water=None,
                               heme_state="fe3-hs")
    assert warnings == []
    assert s.package == "hemo-cys-4zf6" and s.charge == -2
    assert [r["resname"] for r in s.residues] == ["FE1", "HM1"]
    assert len(s.residues[1]["atoms"]) == 42          # 43 heavy atoms minus the Fe
    cys = [l for l in s.ligands if "chain" in l]
    assert [(l["resseq"], l["unidad"], l["clase"]) for l in cys] == \
        [(400, "CM1", "C")]
    bonds = ms.bonds_of([s.to_dict()])
    assert sorted(e["b"]["atom"] for e in bonds) == ["NA", "NB", "NC", "ND", "SG"]
    assert all(e["a"]["resname"] == "FE1" for e in bonds)
    assert {e["b"]["resname"] for e in bonds} == {"CM1", "HM1"}


@pytest.mark.parametrize("state",["fe3-ls", "fe2-hs", "fe2-ls"])
def test_other_state_with_cys_has_no_package_and_aborts(state):
    ats, _ = _heme_4zf6()
    # F901: the message said "published parameters"; the only package that
    # exists for this case (hemo-cys-4zf6) is not published
    with pytest.raises(StageError, match="has NO parameter package"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state=state)


def _opposite_side(fe, cys_sg, d):
    """Point at distance d from the Fe, opposite the Cys (sixth position)."""
    v = [f - s for f, s in zip(fe, cys_sg)]
    n = sum(x * x for x in v) ** 0.5
    return [f + x / n * d for f, x in zip(fe, v)]


def test_p450_with_axial_water_does_not_use_the_pentacoordinate_package():
    ats, fe = _heme_4zf6()
    sg = next(a for a in ats if a.name == "SG")
    o = _opposite_side(fe, (sg.x, sg.y, sg.z), 2.1)
    ats.append(pdbio.Atom("HETATM", 0, "O", "HOH", "A", 900, *o, "O"))
    with pytest.raises(StageError, match="water"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-hs")


def test_ligand_on_the_fe_aborts():
    ats, fe = _heme_4zf6()
    sg = next(a for a in ats if a.name == "SG")
    o = _opposite_side(fe, (sg.x, sg.y, sg.z), 1.8)
    ats.append(pdbio.Atom("HETATM", 0, "O1", "OXY", "A", 157, *o, "O"))
    with pytest.raises(StageError, match="ligand"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-hs")


def test_atom_unknown_to_the_template_aborts():
    ats, _ = _heme_4zf6()
    next(a for a in ats if a.name == "CBC").name = "CXX"
    with pytest.raises(StageError, match="does not know"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-hs")


def test_heme_c_is_not_built_automatically():
    # heme c route since 2026-11-23 (test_heme_c.py): MCPB only, with the
    # thioethers from the _struct_conn; without them it stops, never builds
    ats, _ = _heme_4zf6()
    for a in ats:
        if a.resname == "HEM":
            a.resname = "HEC"
    with pytest.raises(StageError, match="_struct_conn"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-hs")


def test_heme_of_a_dropped_chain_does_not_ask_for_state():
    ats, _ = _heme_4zf6()
    sites, _ = ms.detect(ats, keep_ions=False, zn_water=None, chains={"B"})
    assert sites == []


def test_separate_stops_with_another_water_or_force_field():
    from molechestra.s01_separate import _check_site_force_field
    ats, _ = _heme_4zf6()
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None,
                          heme_state="fe3-hs")
    _check_site_force_field(SimpleNamespace(), [s])     # defaults
    with pytest.raises(PreflightError, match="TIP3P"):
        _check_site_force_field(SimpleNamespace(water="opc"), [s])
    with pytest.raises(PreflightError, match="ff14SB"):
        _check_site_force_field(
            SimpleNamespace(protein_ff="ff19SB", water="tip3p"), [s])


# --------------------------------------------------------------------------- #
# Hemes without a published package: MCPB.py + Psi4                            #
# --------------------------------------------------------------------------- #
def test_without_package_with_mcpb_builds_the_site_for_mcpb():
    from molechestra import metal_mcpb
    ats, fe = _heme_4zf6()
    sg = next(a for a in ats if a.name == "SG")
    o = _opposite_side(fe, (sg.x, sg.y, sg.z), 2.3)
    ats.append(pdbio.Atom("HETATM", 0, "O", "HOH", "A", 801, *o, "O"))
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                          heme_state="fe3-ls")
    assert s.package == "mcpb"
    fe_r, water, hem = s.residues
    assert (fe_r["resname"], fe_r["carga_metal"], fe_r["multiplicidad"]) == \
        ("FE", 3, 2)
    assert water["resname"] == "WAT" and hem["naa"] == "hemo"
    assert hem["resname"] == "HEM" and len(hem["atoms"]) == 42
    assert hem["carga_naa"] == -4
    # Fe3+ + porphyrin/propionates (-4) + Cys thiolate (-1) + H2O
    assert s.charge == -2
    classes = sorted(l["clase"] for l in s.ligands)
    assert classes == ["C", "P", "P", "P", "P", "W"]
    # the transferable template knows nothing about hemes: it is not offered
    assert metal_mcpb.chemical_key([s.to_dict()], "ff14SB", "TIP3P",
                                    False) is None
    signature, waters = metal_mcpb._signature(s.to_dict())
    assert [e["firma"] for e in signature] == ["C:SG"] and waters == 1


def test_mcpb_reads_gaff2_when_there_is_an_organic_residue():
    from molechestra import metal_mcpb
    t = metal_mcpb.input_text([10], ["FE.mol2"], ["HEM.mol2"], "ff14SB",
                                 "TIP3P", 6, frcmods=["HEM.frcmod"])
    assert "frcmod_files HEM.frcmod" in t and "gaff 2" in t
    mono = metal_mcpb.input_text([10], ["ZN.mol2"], [], "ff14SB", "TIP3P", 1)
    # the input of a monoatomic site does not change (its hash is the library
    # key: changing it would invalidate what was already computed)
    assert "gaff" not in mono and "cut_off 2.8" in mono


def test_bis_his_without_mcpb_aborts_with_the_ways_out():
    ats, fe = _heme_4zf6()
    ats = [a for a in ats if a.resname != "CYS"]
    sg = (-5.6780, 0.8990, 28.7490)                     # where the SG was
    for i, d in ((63, 2.0), (39, -2.0)):
        pos = _opposite_side(fe, sg, d) if d > 0 else [
            2 * f - x for f, x in zip(fe, _opposite_side(fe, sg, -d))]
        ats.append(pdbio.Atom("ATOM", 0, "NE2", "HIS", "A", i, *pos, "N"))
    with pytest.raises(StageError, match="metal-sites mcpb"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-ls")
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                          heme_state="fe3-ls")
    assert sorted(l["clase"] for l in s.ligands if "chain" in l) == ["HD", "HD"]
    assert s.charge == -1


def test_heme_package_and_mcpb_in_the_same_system_aborts():
    ats, _ = _heme_4zf6()
    ats.append(pdbio.Atom("HETATM", 0, "CU", "CU", "B", 700, 50.0, 50.0, 50.0,
                          "CU"))
    with pytest.raises(StageError, match="would clash"):
        ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                    heme_state="fe3-hs", charges={"CU": 2}, spins={"CU": 2})


def test_heme_atom_names_start_with_their_element():
    """F124: param takes the heme element from the first letter of the NAME
    (tleap's savepdb writes 'YA' in the element column). That holds only if
    every atom of the template starts with its element."""
    types = {t: e for t, e, _ in ms.PACKAGES["hemo-cys-4zf6"]["tipos"]}
    for a in _mol2(PQ / "HM1.mol2"):
        assert a[1][0] == types[a[5]][0], a


# --------------------------------------------------------------------------- #
# Scientific review (2026-11-13)                                               #
# --------------------------------------------------------------------------- #
def _ligand_via_c(resname, other, d_c, d_other):
    def f(fe, sg):
        return [pdbio.Atom("HETATM", 0, "C", resname, "A", 155,
                           *_opposite_side(fe, sg, d_c), "C"),
                pdbio.Atom("HETATM", 0, other, resname, "A", 155,
                           *_opposite_side(fe, sg, d_other), other)]
    return f


@pytest.mark.parametrize("mcpb", [False, True])
@pytest.mark.parametrize("res,other,dc,do", [("CMO", "O", 1.8, 2.95),
                                            ("CYN", "N", 1.9, 3.05)])
def test_co_or_cn_bound_through_the_c_abort(res, other, dc, do, mcpb):
    """Review: the axis only looked at N/O/S, so a CO or a CN- bound through
    the C slipped through (MbCO went through MCPB without the CO; P450-CO with
    the package)."""
    ats, fe = _heme_4zf6()
    sg = next(a for a in ats if a.name == "SG")
    ats += _ligand_via_c(res, other, dc, do)(fe, (sg.x, sg.y, sg.z))
    with pytest.raises(StageError, match="ligand"):
        ms.detect(ats, keep_ions=False, zn_water=None, mcpb=mcpb,
                    heme_state="fe3-hs")


def test_distal_water_between_2_5_and_2_8_does_not_use_the_pentacoordinate_package():
    """Review: the cutoff that decides penta/hexacoordinate is the MCPB
    cut_off (2.8 A, from the tutorial), not the Fe first-shell one (2.5 A,
    which Harding 2006 calls "an arbitrary definition"; F189)."""
    ats, fe = _heme_4zf6()
    sg = next(a for a in ats if a.name == "SG")
    o = _opposite_side(fe, (sg.x, sg.y, sg.z), 2.6)
    ats.append(pdbio.Atom("HETATM", 0, "O", "HOH", "A", 900, *o, "O"))
    with pytest.raises(StageError, match="2,8|2.8"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-hs")


def test_molechestra_does_not_load_the_force_fields_that_use_the_same_types():
    """Review: in AmberTools 26, amberdyes.dat uses cG/hG and LignAmb25 uses
    cH/cM (measured on the GPU station). They do not clash because molechestra does not
    load them; if it ever did, the package heme would end up with other
    parameters."""
    import molechestra
    clashes = {"amberdyes": {"cG", "hG"}, "LignAmb25": {"cH", "cM"}}
    assert set().union(*clashes.values()) <= set(RENAMING.values())
    root = Path(molechestra.__file__).parent
    for py in root.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for name in clashes:
            assert f"leaprc.{name}" not in text, (py, name)
